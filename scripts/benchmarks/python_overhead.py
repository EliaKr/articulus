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

    PYTHONPATH=build/python python3 scripts/benchmarks/python_overhead.py \\
        --build-dir build --models go2 g1 --robots 32
"""

from __future__ import annotations

import argparse
import csv
import io
import subprocess
from pathlib import Path

import numpy as np

from common import (Results, add_common_arguments, check_options, import_articulus, load_model,
                    precision_dtype, random_states, requested_precisions, time_operation)

MODELS = ("a1", "g1", "go2", "panda", "talos")
ALGORITHMS = ("RNEA", "ABA")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser, MODELS, [32], 200, 2000, precision="double")
    parser.add_argument("--build-dir", help="directory holding the C++ benchmark executables")
    parser.add_argument("--threads", type=int, default=1, help="SIMD worker threads")
    parser.add_argument("--no-torch", action="store_true", help="skip the PyTorch rows")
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
                cpp = cpp_rows(args.build_dir, "articulus_benchmarks", name, robots, precision,
                               args)
                if have_cuda:
                    cpp.update(cpp_rows(args.build_dir, "articulus_cuda_benchmarks", name,
                                        robots, precision, args))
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
                for algorithm in ALGORITHMS:
                    us = time_operation(scalar[algorithm], args.warmup, args.iterations)
                    report(results, summary, model, name, precision, 1, "python-scalar",
                           algorithm, us, cpp, ("CPU", algorithm))
                    us = time_operation(batched[algorithm], args.warmup, args.iterations)
                    report(results, summary, model, name, precision, robots, "python-batch",
                           algorithm, us, cpp, ("SIMD", algorithm))

                if torch is not None:
                    torch_dtype = torch.float32 if precision == "float" else torch.float64
                    tq, tv, ta, ttau = (torch.from_numpy(np.ascontiguousarray(x)).to(torch_dtype)
                                        for x in (q, v, a, tau))
                    tv.requires_grad_(True)
                    calls = {"RNEA": lambda: articulus.torch.rnea(model, tq, tv, ta,
                                                                  threads=args.threads),
                             "ABA": lambda: articulus.torch.aba(model, tq, tv, ttau,
                                                                threads=args.threads)}
                    for algorithm in ALGORITHMS:
                        call = calls[algorithm]
                        with torch.no_grad():
                            us = time_operation(call, args.warmup, args.iterations)
                        report(results, summary, model, name, precision, robots, "python-torch",
                               algorithm, us, cpp, ("SIMD", algorithm))
                        us = time_operation(lambda: call().sum().backward(), args.warmup,
                                            args.iterations)
                        report(results, summary, model, name, precision, robots,
                               "python-torch+grad", algorithm, us, cpp, None)

                if have_cuda:
                    device_model = (articulus.cuda.DeviceModel if precision == "double"
                                    else articulus.cuda.DeviceModel32)(model)
                    batch = (articulus.cuda.Batch if precision == "double"
                             else articulus.cuda.Batch32)(device_model, model, robots)
                    for algorithm in ALGORITHMS:
                        batch.upload(q=q_soa, v=v_soa, a=a_soa, tau=tau_soa)
                        articulus.cuda.synchronize()
                        call = (articulus.cuda.rnea if algorithm == "RNEA" else articulus.cuda.aba)
                        us = time_operation(lambda: call(batch, download=False), args.warmup,
                                            args.iterations, articulus.cuda.synchronize)
                        report(results, summary, model, name, precision, robots, "python-cuda",
                               algorithm, us, cpp, (cuda_backend, algorithm))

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
