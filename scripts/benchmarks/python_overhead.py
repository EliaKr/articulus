#!/usr/bin/env python3
"""Measure what the Python bindings and the PyTorch layer add on top of the C++ calls.

For each model and algorithm (RNEA, ABA) it times, from Python:

    scalar        articulus.rnea(model, q, v, a, workspace=..., out=...) on one robot
    batch         articulus.batch.rnea(workspace, q, v, a) on --robots robots (SIMD)
    torch         articulus.torch.rnea(model, q, v, a) forward on CPU tensors
    torch+grad    the same forward plus .sum().backward() (the analytic VJP)
    cuda          articulus.cuda.rnea(batch, download=False), when a device is available

and, given --build-dir, runs articulus_benchmarks / articulus_cuda_benchmarks for the same
model, batch size and precision and prints the C++ time of the matching row (CPU, SIMD,
CUDA "compute") next to it. The difference is the cost of crossing the binding (argument
conversion, output allocation, dispatch) and, for torch, of autograd bookkeeping. The
Python inputs are random states, not the C++ benchmarks' fixed ones; timings do not
depend on the values.

Both sides run in the same --rounds, one after the other, and each keeps its fastest round, so a
slow spell does not land on one side. An idle GPU drops to its lowest clocks and needs about 0.2 s
of work to come back, which a short warmup does not cover and which costs over 10% of a row, so
the GPU is kept busy right before each CUDA measurement. --cpu pins everything to one core.

    PYTHONPATH=build/python python3 scripts/benchmarks/python_overhead.py \\
        --build-dir build --models go2 g1 --robots 32 --cpu 3
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from common import (Results, add_common_arguments, check_options, import_articulus, load_model,
                    precision_dtype, random_states, requested_precisions, time_operation)

MODELS = ("a1", "g1", "go2", "panda", "talos")
ALGORITHMS = ("RNEA", "ABA")
GPU_WARM_SECONDS = 0.5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser, MODELS, [32], 200, 2000, precision="double")
    parser.add_argument("--build-dir", help="directory holding the C++ benchmark executables")
    parser.add_argument("--threads", type=int, default=1, help="SIMD worker threads")
    parser.add_argument("--no-torch", action="store_true", help="skip the PyTorch rows")
    parser.add_argument("--rounds", type=int, default=3,
                        help="rounds of C++ and Python; each side keeps its fastest")
    parser.add_argument("--cpu", type=int,
                        help="pin this script and the C++ executables to this core (--threads 1)")
    return parser.parse_args()


def cpp_rows(build_dir: str | None, executable: str, model: str, robots: int, precision: str,
             args) -> dict[tuple[str, str], float]:
    """{(backend, algorithm): ns per robot} of the "compute" rows of one C++ run."""
    path = Path(build_dir or "") / executable
    if build_dir is None or not path.exists():
        return {}
    command = [str(path), "--family", "dynamics", "--model", model, "--pose", "neutral",
               "--robots", str(robots), "--precision", precision, "--warmup", str(args.warmup),
               "--iterations", str(args.iterations), "--output", "csv"]
    if executable == "articulus_benchmarks":
        command += ["--threads", str(args.threads)]
    output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    return {(row["backend"], row["algorithm"]): float(row["ns_per_robot"])
            for row in csv.DictReader(io.StringIO(output)) if row["mode"] == "compute"}


def warm_gpu(operation, synchronize) -> None:
    """Keeps the GPU busy long enough to bring it up from its idle clocks."""
    end = time.perf_counter() + GPU_WARM_SECONDS
    while time.perf_counter() < end:
        operation()
        synchronize()


def report(results: Results, summary: list, model, name: str, precision: str, robots: int,
           backend: str, algorithm: str, us: float, cpp: dict, cpp_key) -> None:
    """Records the Python row and, when available, the C++ row it is compared with (as
    backend "C++/<python call>", so the CSV holds both sides of every comparison)."""
    results.record(name, backend, "compute", precision, robots, model.nq, model.nv, algorithm, us)
    if cpp_key and cpp_key in cpp:
        results.record(name, f"C++/{backend}", "compute", precision, robots, model.nq, model.nv,
                       algorithm, cpp[cpp_key] * robots / 1e3)
    python_ns = us * 1e3 / robots
    summary.append((name, precision, algorithm, backend, robots, python_ns,
                    cpp.get(cpp_key) if cpp_key else None))


def main() -> None:
    args = parse_args()
    check_options(args, "threads")
    if args.rounds <= 0:
        raise SystemExit("--rounds must be positive")
    if args.cpu is not None:
        if args.threads != 1:
            raise SystemExit("--cpu needs --threads 1")
        os.sched_setaffinity(0, {args.cpu})
    articulus = import_articulus()
    torch = None
    if not args.no_torch:
        try:
            import torch

            import articulus.torch  # noqa: F401  (the torch layer is a submodule)
        except ImportError:
            print("INFO PyTorch is not installed; skipping the torch rows")
    have_cuda = articulus.cuda is not None and articulus.cuda.is_available()
    results = Results("python_overhead", args.csv)
    summary = []

    for name in args.models:
        for precision in requested_precisions(args.precision):
            dtype = precision_dtype(precision)
            model = load_model(articulus, name, precision)
            for robots in args.robots:
                q, v, a, tau = (x.astype(dtype) for x in
                                random_states(articulus, model, robots, args.seed))
                q_soa, v_soa, a_soa, tau_soa = (np.ascontiguousarray(x.T) for x in (q, v, a, tau))
                workspace = (articulus.Workspace if precision == "double"
                             else articulus.Workspace32)(model)
                batch_workspace = (articulus.batch.BatchWorkspace if precision == "double"
                                   else articulus.batch.BatchWorkspace32)(
                    model, robots, threads=args.threads)
                out = np.empty(model.nv, dtype=dtype)
                cuda_backend = "CUDA-f64" if precision == "double" else "CUDA-f32"
                scalar = {
                    "RNEA": lambda: articulus.rnea(model, q[0], v[0], a[0], workspace=workspace,
                                                   out=out),
                    "ABA": lambda: articulus.aba(model, q[0], v[0], tau[0], workspace=workspace,
                                                 out=out),
                }
                batched = {
                    "RNEA": lambda: articulus.batch.rnea(batch_workspace, q_soa, v_soa, a_soa),
                    "ABA": lambda: articulus.batch.aba(batch_workspace, q_soa, v_soa, tau_soa),
                }
                if have_cuda:
                    device_model = (articulus.cuda.DeviceModel if precision == "double"
                                    else articulus.cuda.DeviceModel32)(model)
                    batch = (articulus.cuda.Batch if precision == "double"
                             else articulus.cuda.Batch32)(device_model, model, robots)
                    batch.upload(q=q_soa, v=v_soa, a=a_soa, tau=tau_soa)
                    articulus.cuda.synchronize()
                    cuda_calls = {"RNEA": articulus.cuda.rnea, "ABA": articulus.cuda.aba}
                if torch is not None:
                    torch_dtype = torch.float32 if precision == "float" else torch.float64
                    tq, tv, ta, ttau = (torch.from_numpy(np.ascontiguousarray(x)).to(torch_dtype)
                                        for x in (q, v, a, tau))
                    tv.requires_grad_(True)
                    torch_calls = {"RNEA": lambda: articulus.torch.rnea(model, tq, tv, ta,
                                                                        threads=args.threads),
                                   "ABA": lambda: articulus.torch.aba(model, tq, tv, ttau,
                                                                      threads=args.threads)}

                cpp = {}
                python = {}

                def keep_fastest(best: dict, rows: dict) -> None:
                    for key, value in rows.items():
                        best[key] = min(value, best.get(key, value))

                for _ in range(args.rounds):
                    keep_fastest(cpp, cpp_rows(args.build_dir, "articulus_benchmarks", name,
                                               robots, precision, args))
                    if have_cuda:
                        warm_gpu(lambda: articulus.cuda.rnea(batch, download=False),
                                 articulus.cuda.synchronize)
                        keep_fastest(cpp, cpp_rows(args.build_dir, "articulus_cuda_benchmarks",
                                                   name, robots, precision, args))
                    rows = {}
                    for algorithm in ALGORITHMS:
                        rows["python-scalar", algorithm] = time_operation(
                            scalar[algorithm], args.warmup, args.iterations)
                        rows["python-batch", algorithm] = time_operation(
                            batched[algorithm], args.warmup, args.iterations)
                    if torch is not None:
                        for algorithm in ALGORITHMS:
                            call = torch_calls[algorithm]
                            with torch.no_grad():
                                rows["python-torch", algorithm] = time_operation(
                                    call, args.warmup, args.iterations)
                            rows["python-torch+grad", algorithm] = time_operation(
                                lambda: call().sum().backward(), args.warmup, args.iterations)
                    if have_cuda:
                        for algorithm in ALGORITHMS:
                            call = cuda_calls[algorithm]
                            launch = lambda: call(batch, download=False)  # noqa: E731
                            warm_gpu(launch, articulus.cuda.synchronize)
                            rows["python-cuda", algorithm] = time_operation(
                                launch, args.warmup, args.iterations, articulus.cuda.synchronize)
                    keep_fastest(python, rows)

                cpp_keys = {"python-scalar": "CPU", "python-batch": "SIMD", "python-torch": "SIMD",
                            "python-torch+grad": None, "python-cuda": cuda_backend}
                for (backend, algorithm), us in python.items():
                    cpp_backend = cpp_keys[backend]
                    report(results, summary, model, name, precision,
                           1 if backend == "python-scalar" else robots, backend, algorithm, us,
                           cpp, (cpp_backend, algorithm) if cpp_backend else None)

    print()
    print("| Model | Precision | Algorithm | Python call | Robots | Python ns/robot "
          "| C++ ns/robot | Overhead ns/robot |")
    print("|---|---|---|---|---:|---:|---:|---:|")
    for name, precision, algorithm, backend, robots, python_ns, cpp_ns in summary:
        cpp_text = "" if cpp_ns is None else f"{cpp_ns:.2f}"
        overhead = "" if cpp_ns is None else f"{python_ns - cpp_ns:.2f}"
        print(f"| {name} | {precision} | {algorithm} | {backend} | {robots} | {python_ns:.2f} "
              f"| {cpp_text} | {overhead} |")


if __name__ == "__main__":
    main()
