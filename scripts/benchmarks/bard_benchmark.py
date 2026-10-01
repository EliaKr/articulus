#!/usr/bin/env python3
"""Compare Bard with Articulus on batched G1 and Go2 dynamics kernels.

The benchmark deliberately separates state preparation from the algorithm calls.  Bard's
``update_kinematics`` and all NumPy/Torch or host/device conversions happen before a timing
region.  The timed regions contain one Jacobian, RNEA, ABA, or CRBA call only.  Articulus
SIMD and CUDA use the corresponding already-populated native-layout batch.

Typical use::

    PYTHONPATH=build-prebuilt-pinocchio/python \
        python3 scripts/benchmarks/bard_benchmark.py --precision float --device both

Install Bard separately as described by its upstream project:
https://github.com/YueWang996/bard-pytorch-dynamics
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
ASSET_DIR = ROOT / "assets" / "urdf"
URDFS = {
    "g1": ASSET_DIR / "g1" / "g1_23dof.urdf",
    "go2": ASSET_DIR / "go2" / "go2.urdf",
}
DEFAULT_FRAMES = {"g1": "head_link", "go2": "FL_foot"}
OPERATIONS = ("Jacobian", "RNEA", "ABA", "CRBA")


@dataclass(frozen=True)
class States:
    """Both layouts are prepared once, before any timed operation."""

    q_soa: np.ndarray
    v_soa: np.ndarray
    a_soa: np.ndarray
    tau_soa: np.ndarray
    q_batch: object
    qd_batch: object
    qdd_batch: object
    tau_batch: object


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Time Bard and Articulus batched Jacobian/RNEA/ABA/CRBA kernels."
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
    parser.add_argument("--backend", choices=("bard", "articulus", "all"), default="all")
    parser.add_argument("--device", choices=("cpu", "cuda", "both"), default="both")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument(
        "--threads", type=int, default=1, help="Articulus SIMD threads (0 = hardware concurrency)"
    )
    parser.add_argument(
        "--torch-threads", type=int, default=1, help="PyTorch CPU threads (0 = PyTorch default)"
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--frame", help="override the default Jacobian frame")
    parser.add_argument(
        "--floating-base", action="store_true", help="build both models with a floating base"
    )
    parser.add_argument(
        "--merge-fixed", choices=("on", "off"), default="on", help="Articulus URDF option"
    )
    return parser.parse_args()


def require_imports():
    try:
        import torch
    except ImportError as error:  # pragma: no cover - depends on the benchmark environment
        raise SystemExit("Bard benchmark requires PyTorch: install Bard's CPU or CUDA extras") from error
    try:
        import bard
    except ImportError as error:  # pragma: no cover - depends on the benchmark environment
        raise SystemExit(
            "Bard is not installed; install it from https://github.com/YueWang996/bard-pytorch-dynamics"
        ) from error
    try:
        import articulus
    except ImportError as error:  # pragma: no cover - depends on the benchmark environment
        raise SystemExit(
            "Articulus is not importable; set PYTHONPATH to the build's python directory"
        ) from error
    return torch, bard, articulus


def precision_types(torch, name: str) -> tuple[object, np.dtype]:
    if name == "float":
        return torch.float32, np.dtype(np.float32)
    return torch.float64, np.dtype(np.float64)


def requested_precisions(name: str) -> Iterable[str]:
    return ("float", "double") if name == "both" else (name,)


def check_positive_options(args: argparse.Namespace) -> None:
    if any(value <= 0 for value in args.robots):
        raise SystemExit("all --robots values must be positive")
    if args.warmup < 0 or args.iterations <= 0:
        raise SystemExit("--warmup must be non-negative and --iterations must be positive")
    if args.threads < 0 or args.torch_threads < 0:
        raise SystemExit("--threads and --torch-threads must be non-negative")


def make_states(articulus, model, robots: int, dtype: np.dtype, seed: int, torch):
    rng = np.random.default_rng(seed + robots)
    q0 = np.asarray(articulus.neutral(model), dtype=dtype)
    q = np.repeat(q0[None, :], robots, axis=0)
    v = rng.uniform(-1.0, 1.0, size=(robots, model.nv)).astype(dtype, copy=False)
    a = rng.uniform(-1.0, 1.0, size=(robots, model.nv)).astype(dtype, copy=False)
    tau = rng.uniform(-1.0, 1.0, size=(robots, model.nv)).astype(dtype, copy=False)

    # Bard's public API is batch-first; Articulus' SIMD/CUDA APIs are batch-last.  These
    # transposes are intentionally outside timing regions.
    q_soa = np.ascontiguousarray(q.T)
    v_soa = np.ascontiguousarray(v.T)
    a_soa = np.ascontiguousarray(a.T)
    tau_soa = np.ascontiguousarray(tau.T)
    device = torch.device("cpu")
    return States(
        q_soa,
        v_soa,
        a_soa,
        tau_soa,
        torch.from_numpy(q).to(device=device),
        torch.from_numpy(v).to(device=device),
        torch.from_numpy(a).to(device=device),
        torch.from_numpy(tau).to(device=device),
    )


def move_bard_states(states: States, torch, dtype, device: str) -> States:
    device_obj = torch.device(device)
    return States(
        states.q_soa,
        states.v_soa,
        states.a_soa,
        states.tau_soa,
        states.q_batch.to(device=device_obj, dtype=dtype),
        states.qd_batch.to(device=device_obj, dtype=dtype),
        states.qdd_batch.to(device=device_obj, dtype=dtype),
        states.tau_batch.to(device=device_obj, dtype=dtype),
    )


def synchronize(device: str, torch, articulus=None) -> None:
    if device == "cuda":
        if articulus is not None:
            articulus.cuda.synchronize()
        else:
            torch.cuda.synchronize()


def time_operation(
    operation: Callable[[], object],
    warmup: int,
    iterations: int,
    synchronize_call: Callable[[], None],
) -> float:
    for _ in range(warmup):
        operation()
    synchronize_call()
    start = time.perf_counter()
    for _ in range(iterations):
        operation()
    synchronize_call()
    return 1.0e6 * (time.perf_counter() - start) / iterations


def bard_output(operation: str, output) -> np.ndarray:
    """Convert Bard's batch-first result to Articulus' batch-last convention."""
    result = output.detach().cpu().numpy()
    if operation == "Jacobian":
        # Bard uses [linear; angular] spatial rows, while Articulus uses [angular; linear].
        return np.transpose(result[:, [3, 4, 5, 0, 1, 2], :], (1, 2, 0))
    if operation in ("RNEA", "ABA"):
        return np.transpose(result, (1, 0))
    if operation == "CRBA":
        return np.transpose(result, (1, 2, 0))
    raise ValueError(f"unknown operation: {operation}")


def checksum(array: np.ndarray) -> float:
    return float(np.sum(np.asarray(array, dtype=np.float64), dtype=np.float64))


def compare_outputs(
    model_name: str,
    backend: str,
    device: str,
    precision: str,
    robots: int,
    operation: str,
    bard_result: np.ndarray | None,
    articulus_result: np.ndarray,
) -> None:
    actual = np.asarray(articulus_result)
    actual_checksum = checksum(actual)
    if bard_result is None:
        print(
            "CHECK "
            f"model={model_name} backend={backend} device={device} precision={precision} "
            f"robots={robots} operation={operation} checksum={actual_checksum:.9g}"
        )
        return

    expected = np.asarray(bard_result)
    if expected.shape != actual.shape:
        raise RuntimeError(
            f"{model_name} {operation}: Bard shape {expected.shape} differs from "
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
        f"model={model_name} backend={backend} device={device} precision={precision} "
        f"robots={robots} operation={operation} "
        f"bard_checksum={checksum(expected):.9g} articulus_checksum={actual_checksum:.9g} "
        f"max_abs_diff={difference:.9g} status={status}"
    )
    if not matches:
        raise RuntimeError(
            f"{model_name} {operation}: Bard and Articulus results differ "
            f"(max_abs_diff={difference:g})"
        )


def print_result(
    model: str,
    backend: str,
    device: str,
    precision: str,
    robots: int,
    nq: int,
    nv: int,
    operation: str,
    batch_us: float,
) -> None:
    print(
        "RESULT "
        f"model={model} backend={backend} device={device} precision={precision} "
        f"robots={robots} nq={nq} nv={nv} operation={operation} "
        f"batch_us={batch_us:.4f} per_robot_us={batch_us / robots:.6f}"
    )


def run_bard(
    args,
    torch,
    bard,
    articulus,
    model_name: str,
    path: Path,
    precision: str,
    device: str,
) -> dict[int, dict[str, np.ndarray]]:
    dtype, np_dtype = precision_types(torch, precision)
    articulus_model = articulus.load_urdf(
        str(path),
        merge_fixed_joints=args.merge_fixed == "on",
        free_floating_base=args.floating_base,
    )
    model = bard.build_model_from_urdf(path, floating_base=args.floating_base).to(
        dtype=dtype, device=device
    )
    frame_name = args.frame or DEFAULT_FRAMES[model_name]
    frame = model.get_frame_id(frame_name)
    max_robots = max(args.robots)
    data = bard.create_data(model, max_batch_size=max_robots)
    if model.nq != articulus_model.nq or model.nv != articulus_model.nv:
        raise RuntimeError(
            f"{model_name}: Bard dimensions ({model.nq}, {model.nv}) differ from "
            f"Articulus ({articulus_model.nq}, {articulus_model.nv})"
        )
    results = {}
    with torch.inference_mode():
        for robots in args.robots:
            states = make_states(articulus, articulus_model, robots, np_dtype, args.seed, torch)
            states = move_bard_states(states, torch, dtype, device)

            def prepare(with_velocity: bool) -> None:
                bard.update_kinematics(
                    model, data, states.q_batch, states.qd_batch if with_velocity else None
                )

            operations = {
                "Jacobian": lambda: bard.jacobian(
                    model, data, frame, reference_frame="local"
                ),
                "RNEA": lambda: bard.rnea(model, data, states.qdd_batch),
                "ABA": lambda: bard.aba(model, data, states.tau_batch),
                "CRBA": lambda: bard.crba(model, data),
            }
            results[robots] = {}
            for operation in OPERATIONS:
                prepare(operation in ("RNEA", "ABA"))
                elapsed = time_operation(
                    operations[operation],
                    args.warmup,
                    args.iterations,
                    lambda: synchronize(device, torch),
                )
                print_result(
                    model_name,
                    "Bard",
                    device,
                    precision,
                    robots,
                    model.nq,
                    model.nv,
                    operation,
                    elapsed,
                )
                prepare(operation in ("RNEA", "ABA"))
                results[robots][operation] = bard_output(operation, operations[operation]())
    return results


def run_articulus_simd(
    args,
    torch,
    articulus,
    model_name: str,
    path: Path,
    precision: str,
    bard_results: dict[int, dict[str, np.ndarray]] | None,
) -> None:
    _, np_dtype = precision_types(torch, precision)
    model64 = articulus.load_urdf(
        str(path),
        merge_fixed_joints=args.merge_fixed == "on",
        free_floating_base=args.floating_base,
    )
    model = model64 if precision == "double" else model64.to_float32()
    frame = model.frame_index(args.frame or DEFAULT_FRAMES[model_name])
    workspace_type = (
        articulus.batch.BatchWorkspace if precision == "double" else articulus.batch.BatchWorkspace32
    )
    for robots in args.robots:
        states = make_states(articulus, model, robots, np_dtype, args.seed, torch)
        workspace = workspace_type(model, robots, threads=args.threads)
        operations = {
            "Jacobian": lambda: articulus.batch.frame_jacobian(workspace, states.q_soa, frame),
            "RNEA": lambda: articulus.batch.rnea(
                workspace, states.q_soa, states.v_soa, states.a_soa
            ),
            "ABA": lambda: articulus.batch.aba(
                workspace, states.q_soa, states.v_soa, states.tau_soa
            ),
            "CRBA": lambda: articulus.batch.crba(workspace, states.q_soa),
        }
        for operation in OPERATIONS:
            elapsed = time_operation(operations[operation], args.warmup, args.iterations, lambda: None)
            print_result(
                model_name,
                "Articulus-SIMD",
                "cpu",
                precision,
                robots,
                model.nq,
                model.nv,
                operation,
                elapsed,
            )
            result = operations[operation]()
            compare_outputs(
                model_name,
                "Articulus-SIMD",
                "cpu",
                precision,
                robots,
                operation,
                None if bard_results is None else bard_results[robots][operation],
                result,
            )


def run_articulus_cuda(
    args,
    torch,
    articulus,
    model_name: str,
    path: Path,
    precision: str,
    bard_results: dict[int, dict[str, np.ndarray]] | None,
) -> None:
    if articulus.cuda is None or not articulus.cuda.is_available():
        return
    _, np_dtype = precision_types(torch, precision)
    model64 = articulus.load_urdf(
        str(path),
        merge_fixed_joints=args.merge_fixed == "on",
        free_floating_base=args.floating_base,
    )
    model = model64 if precision == "double" else model64.to_float32()
    frame = model.frame_index(args.frame or DEFAULT_FRAMES[model_name])
    device_model_type = (
        articulus.cuda.DeviceModel if precision == "double" else articulus.cuda.DeviceModel32
    )
    batch_type = articulus.cuda.Batch if precision == "double" else articulus.cuda.Batch32
    for robots in args.robots:
        states = make_states(articulus, model, robots, np_dtype, args.seed, torch)
        device_model = device_model_type(model)
        batch = batch_type(device_model, model, robots)
        # Upload once; no upload/download is performed by any timed operation.
        batch.upload(q=states.q_soa, v=states.v_soa, a=states.a_soa, tau=states.tau_soa)
        articulus.cuda.synchronize()
        operations = {
            "Jacobian": lambda: articulus.cuda.frame_jacobian(
                batch, frame, download=False
            ),
            "RNEA": lambda: articulus.cuda.rnea(batch, download=False),
            "ABA": lambda: articulus.cuda.aba(batch, download=False),
            "CRBA": lambda: articulus.cuda.crba(batch, download=False),
        }
        for operation in OPERATIONS:
            if operation == "ABA":
                # RNEA writes its torque result into the CUDA batch. Restore the independent ABA
                # input before timing so operation order cannot affect either timing or checks.
                batch.upload(tau=states.tau_soa)
                articulus.cuda.synchronize()
            elapsed = time_operation(
                operations[operation],
                args.warmup,
                args.iterations,
                articulus.cuda.synchronize,
            )
            print_result(
                model_name,
                "Articulus-CUDA",
                "cuda",
                precision,
                robots,
                model.nq,
                model.nv,
                operation,
                elapsed,
            )
            if operation == "ABA":
                batch.upload(tau=states.tau_soa)
                articulus.cuda.synchronize()
            if operation == "Jacobian":
                result = articulus.cuda.frame_jacobian(batch, frame)
            elif operation == "RNEA":
                result = articulus.cuda.rnea(batch)
            elif operation == "ABA":
                result = articulus.cuda.aba(batch)
            else:
                result = articulus.cuda.crba(batch)
            compare_outputs(
                model_name,
                "Articulus-CUDA",
                "cuda",
                precision,
                robots,
                operation,
                None if bard_results is None else bard_results[robots][operation],
                result,
            )


def main() -> None:
    args = parse_args()
    check_positive_options(args)
    torch, bard, articulus = require_imports()
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)

    if args.device in ("cuda", "both") and not torch.cuda.is_available():
        if args.device == "cuda":
            raise SystemExit("--device cuda requested but PyTorch has no CUDA device")
        print("INFO PyTorch CUDA unavailable; skipping Bard/Articulus CUDA rows")

    backends = ("bard", "articulus") if args.backend == "all" else (args.backend,)
    for model_name in args.models:
        path = URDFS[model_name]
        for precision in requested_precisions(args.precision):
            if "bard" in backends:
                if args.device in ("cpu", "both"):
                    bard_results = run_bard(
                        args, torch, bard, articulus, model_name, path, precision, "cpu"
                    )
                else:
                    bard_results = None
                if args.device in ("cuda", "both") and torch.cuda.is_available():
                    cuda_bard_results = run_bard(
                        args, torch, bard, articulus, model_name, path, precision, "cuda"
                    )
                else:
                    cuda_bard_results = None
            else:
                bard_results = None
                cuda_bard_results = None
            if "articulus" in backends:
                if args.device in ("cpu", "both"):
                    run_articulus_simd(
                        args, torch, articulus, model_name, path, precision, bard_results
                    )
                if args.device in ("cuda", "both"):
                    run_articulus_cuda(
                        args, torch, articulus, model_name, path, precision, cuda_bard_results
                    )


if __name__ == "__main__":
    main()
