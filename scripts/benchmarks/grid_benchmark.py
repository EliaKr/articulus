#!/usr/bin/env python3
"""Compare GRiD with Articulus on batched Go2 and G1 dynamics kernels (CUDA only).

GRiD (https://github.com/A2R-Lab/GRiD) turns a URDF into per-robot CUDA kernels via its own
code generator. This script feeds Articulus's own Go2/G1 URDF assets into GRiD's
``register_robot`` -- not GRiD's bundled copies -- so both libraries load byte-identical
models, then times RNEA, ABA, CRBA and Minv: the one-for-one subset GRiD's numpy handle
exposes. There is no Jacobian row: GRiD's analogue (``end_effector_pose_gradient``) is
end-effector-specific, not an arbitrary-frame ``frame_jacobian`` like Articulus/Bard's, so it
is intentionally excluded here, the same way the Bard comparison documents its own exclusions
(see ``bard_benchmark.py`` and the "Important comparison details" section of
``docs/benchmarks.md``).

Model registration (URDF parsing, CUDA codegen, nvcc compile, caching under
``~/.cache/grid-rbd/``) happens once per (model, precision), before any timed region --
mirroring ``bard_benchmark.py``'s own ``build_model_from_urdf`` discipline. The timed region
for each operation is exactly one call; no array conversion happens inside it.

GRiD's numpy handle always returns a host array (there is no device-resident/no-download mode
on this backend, unlike Articulus's CUDA path), so every GRiD timing here is inherently
end-to-end. Articulus is therefore timed and printed in *both* modes -- "compute" (``download=
False``, device-resident) and "end-to-end" (``download=True``) -- but only the end-to-end row is
the fair comparison against GRiD; the compute row is for context, same spirit as the "C / E"
pairs in ``docs/benchmarks.md``.

Only use Go2 and G1 (the two robots common to Articulus's assets, GRiD's shipped config, and
the existing Bard comparison), and only ``algorithm_list=["inverse_dynamics", "aba", "crba",
"minv"]`` -- GRiD's *default* registration also builds every second-order-derivative/Hessian/
MuJoCo-convention kernel, which is unnecessary here and, for a floating base, can take many
minutes to compile (not a hang; see GRiD's own ``docs/agent_debugging_guide.md`` on
distinguishing a slow ``cicc``/``ptxas`` compile from an actual hang). Restricting
``algorithm_list`` to what this script needs cuts Go2 registration from an unbounded multi-
minute compile to about 20 seconds.

Conventions. GRiD/Pinocchio and Articulus disagree on two floating-base layouts; this script
converts between them outside every timed region, derived empirically against this script's
own gravity-only and random-state checks (not assumed from documentation):

  * ``q``: Articulus is ``[qw, qx, qy, qz, px, py, pz, joints...]``; GRiD/Pinocchio is
    ``[px, py, pz, qx, qy, qz, qw, joints...]`` (position first, quaternion xyzw).
  * ``v``/``a``/``tau`` (and the first 6 rows/columns of ``M``/``Minv``): Articulus's floating
    block is ``[angular; linear]``; GRiD/Pinocchio's is ``[linear; angular]``. The joint portion
    (index 6 onward) is identical in both and needs no permutation.

Install GRiD separately (it is not vendored into Articulus's build):

    git clone --recurse-submodules https://github.com/A2R-Lab/GRiD
    cd GRiD && bash install/base_install.sh      # creates GRiD/.venv with grid_rbd installed

Typical use (GRiD's own venv python, with Articulus's build on PYTHONPATH):

    PYTHONPATH=build-python/python /path/to/GRiD/.venv/bin/python3 \\
        scripts/benchmarks/grid_benchmark.py --precision float --robots 16 64 1024
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
ASSET_DIR = ROOT / "assets" / "urdf"
URDFS = {
    "go2": ASSET_DIR / "go2" / "go2.urdf",
    "g1": ASSET_DIR / "g1" / "g1_23dof.urdf",
}
OPERATIONS = ("RNEA", "ABA", "CRBA", "Minv")
ALGORITHM_LIST = ["inverse_dynamics", "aba", "crba", "minv"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Time GRiD and Articulus CUDA RNEA/ABA/CRBA/Minv on Go2 and G1."
    )
    parser.add_argument("--models", nargs="+", choices=tuple(URDFS), default=list(URDFS))
    parser.add_argument(
        "--robots",
        nargs="+",
        type=int,
        default=[1, 16, 32, 64, 128, 256, 1024, 2048, 4096],
        help="batch sizes to benchmark",
    )
    parser.add_argument("--precision", choices=("float", "double", "both"), default="float")
    parser.add_argument(
        "--backend", choices=("grid", "cuda", "simd", "all"), default="all",
        help="'cuda' and 'simd' both mean Articulus; 'all' runs GRiD + both Articulus backends",
    )
    parser.add_argument(
        "--simd-threads",
        nargs="+",
        type=int,
        default=[1],
        help="Articulus SIMD worker thread counts to report, one column each (0 = hardware "
        "concurrency)",
    )
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="ignore GRiD's .so cache and recompile (e.g. after editing GRiD itself)",
    )
    return parser.parse_args()


def check_positive_options(args: argparse.Namespace) -> None:
    if any(value <= 0 for value in args.robots):
        raise SystemExit("all --robots values must be positive")
    if args.warmup < 0 or args.iterations <= 0:
        raise SystemExit("--warmup must be non-negative and --iterations must be positive")
    if any(value < 0 for value in args.simd_threads):
        raise SystemExit("all --simd-threads values must be non-negative")


def require_imports():
    try:
        import grid_rbd
    except ImportError as error:  # pragma: no cover - depends on the benchmark environment
        raise SystemExit(
            "grid_rbd is not installed; see this script's module docstring for GRiD's install "
            "steps (https://github.com/A2R-Lab/GRiD)"
        ) from error
    try:
        import articulus
    except ImportError as error:  # pragma: no cover - depends on the benchmark environment
        raise SystemExit(
            "Articulus is not importable; set PYTHONPATH to the build's python directory"
        ) from error
    return grid_rbd, articulus


def precision_dtype(name: str) -> np.dtype:
    return np.dtype(np.float32) if name == "float" else np.dtype(np.float64)


def requested_precisions(name: str) -> Iterable[str]:
    return ("float", "double") if name == "both" else (name,)


def floating_swap(nv: int) -> np.ndarray:
    """Permutation swapping Articulus's floating-base [angular; linear] tangent block for
    GRiD/Pinocchio's [linear; angular] one. An involution: applying it twice is the identity,
    so the same permutation converts in either direction."""
    return np.array([3, 4, 5, 0, 1, 2] + list(range(6, nv)))


def articulus_q_to_grid(q: np.ndarray) -> np.ndarray:
    """[qw, qx, qy, qz, px, py, pz, joints...] -> [px, py, pz, qx, qy, qz, qw, joints...]."""
    out = np.empty_like(q)
    out[..., 0:3] = q[..., 4:7]
    out[..., 3:6] = q[..., 1:4]
    out[..., 6] = q[..., 0]
    out[..., 7:] = q[..., 7:]
    return out


@dataclass(frozen=True)
class States:
    """Both layouts are prepared once, before any timed operation."""

    q_art: np.ndarray  # (nq, B) batch-last, Articulus q layout
    v_art: np.ndarray  # (nv, B)
    a_art: np.ndarray  # (nv, B)
    tau_art: np.ndarray  # (nv, B)
    q_grid: np.ndarray  # (B, nq) batch-first, GRiD q layout
    qd_grid: np.ndarray  # (B, nv) batch-first, GRiD v layout
    qdd_grid: np.ndarray  # (B, nv)
    tau_grid: np.ndarray  # (B, nv)


def make_states(
    articulus, model, robots: int, dtype: np.dtype, seed: int, perm: np.ndarray
) -> States:
    rng = np.random.default_rng(seed + robots)
    q0 = np.asarray(articulus.neutral(model), dtype=np.float64)
    q = np.repeat(q0[None, :], robots, axis=0)
    v = rng.uniform(-1.0, 1.0, size=(robots, model.nv))
    a = rng.uniform(-1.0, 1.0, size=(robots, model.nv))
    tau = rng.uniform(-1.0, 1.0, size=(robots, model.nv))

    q_grid = articulus_q_to_grid(q).astype(dtype, copy=False)
    qd_grid = v[:, perm].astype(dtype, copy=False)
    qdd_grid = a[:, perm].astype(dtype, copy=False)
    tau_grid = tau[:, perm].astype(dtype, copy=False)

    return States(
        np.ascontiguousarray(q.astype(dtype, copy=False).T),
        np.ascontiguousarray(v.astype(dtype, copy=False).T),
        np.ascontiguousarray(a.astype(dtype, copy=False).T),
        np.ascontiguousarray(tau.astype(dtype, copy=False).T),
        np.ascontiguousarray(q_grid),
        np.ascontiguousarray(qd_grid),
        np.ascontiguousarray(qdd_grid),
        np.ascontiguousarray(tau_grid),
    )


def time_operation(operation, warmup: int, iterations: int, synchronize_call) -> float:
    for _ in range(warmup):
        operation()
    synchronize_call()
    start = time.perf_counter()
    for _ in range(iterations):
        operation()
    synchronize_call()
    return 1.0e6 * (time.perf_counter() - start) / iterations


def checksum(array) -> float:
    values = np.asarray(array, dtype=np.float64)
    return float(np.sum(values + values * values, dtype=np.float64))


def grid_output_to_articulus(operation: str, output: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Convert GRiD's batch-first result to Articulus's batch-last, Articulus-convention
    layout: swap the floating block back, then move the batch axis to the end."""
    if operation in ("RNEA", "ABA"):
        return np.transpose(output[:, perm], (1, 0))
    if operation in ("CRBA", "Minv"):
        return np.transpose(output[:, perm][:, :, perm], (1, 2, 0))
    raise ValueError(f"unknown operation: {operation}")


def compare_outputs(
    model_name: str,
    backend: str,
    precision: str,
    robots: int,
    operation: str,
    grid_result: np.ndarray | None,
    articulus_result: np.ndarray,
) -> None:
    actual = np.asarray(articulus_result)
    actual_checksum = checksum(actual)
    if grid_result is None:
        print(
            "CHECK "
            f"model={model_name} backend={backend} precision={precision} robots={robots} "
            f"operation={operation} checksum={actual_checksum:.9g}"
        )
        return
    expected = np.asarray(grid_result)
    if expected.shape != actual.shape:
        raise RuntimeError(
            f"{model_name} {operation}: GRiD shape {expected.shape} differs from "
            f"Articulus shape {actual.shape}"
        )
    difference = float(np.max(np.abs(expected.astype(np.float64) - actual.astype(np.float64))))
    if precision == "float":
        matches = np.allclose(expected, actual, rtol=2.0e-4, atol=2.0e-3)
    else:
        matches = np.allclose(expected, actual, rtol=1.0e-8, atol=1.0e-9)
    status = "ok" if matches else "mismatch"
    print(
        "CHECK "
        f"model={model_name} backend={backend} precision={precision} robots={robots} "
        f"operation={operation} grid_checksum={checksum(expected):.9g} "
        f"articulus_checksum={actual_checksum:.9g} max_abs_diff={difference:.9g} status={status}"
    )
    if not matches:
        raise RuntimeError(
            f"{model_name} {operation}: GRiD and Articulus results differ "
            f"(max_abs_diff={difference:g})"
        )


def print_result(
    model: str,
    backend: str,
    mode: str,
    precision: str,
    robots: int,
    nq: int,
    nv: int,
    operation: str,
    batch_us: float,
) -> None:
    print(
        "RESULT "
        f"model={model} backend={backend} mode={mode} precision={precision} robots={robots} "
        f"nq={nq} nv={nv} operation={operation} "
        f"batch_us={batch_us:.4f} per_robot_us={batch_us / robots:.6f}"
    )


def run_grid(
    args,
    grid_rbd,
    articulus,
    model_name: str,
    path: Path,
    precision: str,
    articulus_model,
) -> dict[int, dict[str, np.ndarray]]:
    dtype = precision_dtype(precision)
    handle = grid_rbd.register_robot(
        name=f"{model_name}_articulus_bench",
        urdf_path=str(path),
        floating_base=True,
        max_batch_size=max(args.robots),
        dtype="float32" if precision == "float" else "float64",
        allow_fp64=(precision == "double"),
        algorithm_list=ALGORITHM_LIST,
        force_rebuild=args.force_rebuild,
    )
    if handle.num_joints != articulus_model.nq or handle.num_vel != articulus_model.nv:
        raise RuntimeError(
            f"{model_name}: GRiD dimensions ({handle.num_joints}, {handle.num_vel}) differ "
            f"from Articulus ({articulus_model.nq}, {articulus_model.nv})"
        )
    perm = floating_swap(articulus_model.nv)
    results: dict[int, dict[str, np.ndarray]] = {}
    for robots in args.robots:
        states = make_states(articulus, articulus_model, robots, dtype, args.seed, perm)
        operations = {
            "RNEA": lambda: handle.inverse_dynamics(
                states.q_grid, states.qd_grid, states.qdd_grid
            ),
            "ABA": lambda: handle.aba(states.q_grid, states.qd_grid, states.tau_grid),
            "CRBA": lambda: handle.crba(states.q_grid),
            "Minv": lambda: handle.minv(states.q_grid),
        }
        results[robots] = {}
        for operation in OPERATIONS:
            elapsed = time_operation(
                operations[operation], args.warmup, args.iterations, lambda: None
            )
            print_result(
                model_name,
                "GRiD",
                "end-to-end",
                precision,
                robots,
                handle.num_joints,
                handle.num_vel,
                operation,
                elapsed,
            )
            results[robots][operation] = grid_output_to_articulus(
                operation, operations[operation](), perm
            )
    return results


def run_articulus_cuda(
    args,
    articulus,
    model_name: str,
    path: Path,
    precision: str,
    grid_results: dict[int, dict[str, np.ndarray]] | None,
) -> None:
    if articulus.cuda is None or not articulus.cuda.is_available():
        return
    dtype = precision_dtype(precision)
    model64 = articulus.load_urdf(str(path), merge_fixed_joints=True, free_floating_base=True)
    model = model64 if precision == "double" else model64.to_float32()
    device_model_type = (
        articulus.cuda.DeviceModel if precision == "double" else articulus.cuda.DeviceModel32
    )
    batch_type = articulus.cuda.Batch if precision == "double" else articulus.cuda.Batch32
    perm = floating_swap(model.nv)
    for robots in args.robots:
        states = make_states(articulus, model, robots, dtype, args.seed, perm)
        device_model = device_model_type(model)
        batch = batch_type(device_model, model, robots)
        batch.upload(q=states.q_art, v=states.v_art, a=states.a_art, tau=states.tau_art)
        articulus.cuda.synchronize()
        operations = {
            "RNEA": lambda download: articulus.cuda.rnea(batch, download=download),
            "ABA": lambda download: articulus.cuda.aba(batch, download=download),
            "CRBA": lambda download: articulus.cuda.crba(batch, download=download),
            "Minv": lambda download: articulus.cuda.crba_derivatives(batch, download=download),
        }
        for operation in OPERATIONS:
            if operation == "ABA":
                # RNEA writes its torque result into the CUDA batch. Restore the independent
                # ABA input before timing so operation order cannot affect either timing or
                # checks.
                batch.upload(tau=states.tau_art)
                articulus.cuda.synchronize()
            for mode, download in (("compute", False), ("end-to-end", True)):
                elapsed = time_operation(
                    lambda: operations[operation](download),
                    args.warmup,
                    args.iterations,
                    articulus.cuda.synchronize,
                )
                print_result(
                    model_name, "Articulus-CUDA", mode, precision, robots,
                    model.nq, model.nv, operation, elapsed,
                )
            if operation == "ABA":
                batch.upload(tau=states.tau_art)
                articulus.cuda.synchronize()
            result = operations[operation](True)
            compare_outputs(
                model_name,
                "Articulus-CUDA",
                precision,
                robots,
                operation,
                None if grid_results is None else grid_results[robots][operation],
                result,
            )


def run_articulus_simd(
    args,
    articulus,
    model_name: str,
    path: Path,
    precision: str,
    threads: int,
    grid_results: dict[int, dict[str, np.ndarray]] | None,
) -> None:
    dtype = precision_dtype(precision)
    model64 = articulus.load_urdf(str(path), merge_fixed_joints=True, free_floating_base=True)
    model = model64 if precision == "double" else model64.to_float32()
    workspace_type = (
        articulus.batch.BatchWorkspace
        if precision == "double"
        else articulus.batch.BatchWorkspace32
    )
    perm = floating_swap(model.nv)
    backend_label = f"Articulus-SIMD-t{threads}"
    for robots in args.robots:
        states = make_states(articulus, model, robots, dtype, args.seed, perm)
        workspace = workspace_type(model, robots, threads=threads)
        operations = {
            "RNEA": lambda: articulus.batch.rnea(
                workspace, states.q_art, states.v_art, states.a_art
            ),
            "ABA": lambda: articulus.batch.aba(
                workspace, states.q_art, states.v_art, states.tau_art
            ),
            "CRBA": lambda: articulus.batch.crba(workspace, states.q_art),
            "Minv": lambda: articulus.batch.crba_derivatives(workspace, states.q_art),
        }
        for operation in OPERATIONS:
            elapsed = time_operation(
                operations[operation], args.warmup, args.iterations, lambda: None
            )
            print_result(
                model_name, backend_label, "end-to-end", precision, robots,
                model.nq, model.nv, operation, elapsed,
            )
            result = operations[operation]()
            compare_outputs(
                model_name,
                backend_label,
                precision,
                robots,
                operation,
                None if grid_results is None else grid_results[robots][operation],
                result,
            )


def main() -> None:
    args = parse_args()
    check_positive_options(args)
    grid_rbd, articulus = require_imports()
    if not articulus.cuda.is_available():
        raise SystemExit("Articulus has no CUDA device available")

    backends = ("grid", "cuda", "simd") if args.backend == "all" else (args.backend,)
    for model_name in args.models:
        path = URDFS[model_name]
        for precision in requested_precisions(args.precision):
            articulus_model = articulus.load_urdf(
                str(path), merge_fixed_joints=True, free_floating_base=True
            )
            grid_results = None
            if "grid" in backends:
                grid_results = run_grid(
                    args, grid_rbd, articulus, model_name, path, precision, articulus_model
                )
            if "cuda" in backends:
                run_articulus_cuda(args, articulus, model_name, path, precision, grid_results)
            if "simd" in backends:
                for threads in args.simd_threads:
                    run_articulus_simd(
                        args, articulus, model_name, path, precision, threads, grid_results
                    )


if __name__ == "__main__":
    main()
