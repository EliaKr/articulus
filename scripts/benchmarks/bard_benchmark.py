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
from dataclasses import dataclass

import numpy as np

from common import (URDFS, Results, add_common_arguments, check_options, compare_outputs,
                    import_articulus, load_model, precision_dtype, random_states,
                    requested_precisions, time_operation)

# Bard does not support the mimic joints of the Panda and Talos assets.
MODELS = ("g1", "go2")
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
    add_common_arguments(parser, MODELS, [1, 16, 32, 64, 128, 256, 1024, 2048, 4096], 50, 200)
    parser.add_argument("--backend", choices=("bard", "articulus", "all"), default="all")
    parser.add_argument("--device", choices=("cpu", "cuda", "both"), default="both")
    parser.add_argument(
        "--threads", type=int, default=1, help="Articulus SIMD threads (0 = hardware concurrency)"
    )
    parser.add_argument(
        "--torch-threads", type=int, default=1, help="PyTorch CPU threads (0 = PyTorch default)"
    )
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
    return torch, bard, import_articulus()


def torch_dtype(torch, name: str):
    return torch.float32 if name == "float" else torch.float64


def make_states(articulus, model, robots: int, dtype: np.dtype, seed: int, torch):
    q, v, a, tau = (x.astype(dtype, copy=False) for x in random_states(articulus, model, robots, seed))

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


def check(model_name: str, backend: str, device: str, precision: str, robots: int,
          operation: str, bard_result: np.ndarray | None, articulus_result) -> None:
    compare_outputs(
        f"model={model_name} backend={backend} device={device} precision={precision} "
        f"robots={robots} operation={operation}",
        "Bard", bard_result, articulus_result, precision)


def run_bard(
    args,
    results_out: Results,
    torch,
    bard,
    articulus,
    model_name: str,
    precision: str,
    device: str,
) -> dict[int, dict[str, np.ndarray]]:
    dtype, np_dtype = torch_dtype(torch, precision), precision_dtype(precision)
    articulus_model = load_model(articulus, model_name, "double", args.merge_fixed == "on",
                                 args.floating_base)
    model = bard.build_model_from_urdf(URDFS[model_name], floating_base=args.floating_base).to(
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
                results_out.record(model_name, f"Bard-{device.upper()}", "compute", precision,
                                   robots, model.nq, model.nv, operation, elapsed)
                prepare(operation in ("RNEA", "ABA"))
                results[robots][operation] = bard_output(operation, operations[operation]())
    return results


def run_articulus_simd(
    args,
    results_out: Results,
    torch,
    articulus,
    model_name: str,
    precision: str,
    bard_results: dict[int, dict[str, np.ndarray]] | None,
) -> None:
    np_dtype = precision_dtype(precision)
    model = load_model(articulus, model_name, precision, args.merge_fixed == "on",
                       args.floating_base)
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
            elapsed = time_operation(operations[operation], args.warmup, args.iterations)
            results_out.record(model_name, "Articulus-SIMD", "compute", precision, robots,
                               model.nq, model.nv, operation, elapsed)
            result = operations[operation]()
            check(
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
    results_out: Results,
    torch,
    articulus,
    model_name: str,
    precision: str,
    bard_results: dict[int, dict[str, np.ndarray]] | None,
) -> None:
    if articulus.cuda is None or not articulus.cuda.is_available():
        return
    np_dtype = precision_dtype(precision)
    model = load_model(articulus, model_name, precision, args.merge_fixed == "on",
                       args.floating_base)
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
            results_out.record(model_name, "Articulus-CUDA", "compute", precision, robots,
                               model.nq, model.nv, operation, elapsed)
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
            check(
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
    check_options(args, "threads", "torch_threads")
    torch, bard, articulus = require_imports()
    results_out = Results("bard", args.csv)
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)

    if args.device in ("cuda", "both") and not torch.cuda.is_available():
        if args.device == "cuda":
            raise SystemExit("--device cuda requested but PyTorch has no CUDA device")
        print("INFO PyTorch CUDA unavailable; skipping Bard/Articulus CUDA rows")

    backends = ("bard", "articulus") if args.backend == "all" else (args.backend,)
    for model_name in args.models:
        for precision in requested_precisions(args.precision):
            if "bard" in backends:
                if args.device in ("cpu", "both"):
                    bard_results = run_bard(
                        args, results_out, torch, bard, articulus, model_name, precision, "cpu"
                    )
                else:
                    bard_results = None
                if args.device in ("cuda", "both") and torch.cuda.is_available():
                    cuda_bard_results = run_bard(
                        args, results_out, torch, bard, articulus, model_name, precision, "cuda"
                    )
                else:
                    cuda_bard_results = None
            else:
                bard_results = None
                cuda_bard_results = None
            if "articulus" in backends:
                if args.device in ("cpu", "both"):
                    run_articulus_simd(
                        args, results_out, torch, articulus, model_name, precision, bard_results
                    )
                if args.device in ("cuda", "both"):
                    run_articulus_cuda(
                        args, results_out, torch, articulus, model_name, precision,
                        cuda_bard_results
                    )


if __name__ == "__main__":
    main()
