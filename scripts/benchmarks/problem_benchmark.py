#!/usr/bin/env python3
"""Whole-problem benchmarks: Articulus, GRiD, frax and Bard solving the same problems.

Six problems (see problems/spec.py for every constant), each at 1-4096 robots on G1 and Go2
with a floating base (IK on G1 only):

    sim         forward simulation: PD control, semi-implicit Euler, 100 steps of 1 ms
    sim_dr      the same with per-robot inertias (domain randomization)
    trajopt_fd  one trajectory-optimization iteration on forward dynamics: a, da/dq, da/dv,
                da/dtau at every knot, from host inputs to host outputs
    trajopt_id  the same on inverse dynamics: tau, dtau/dq, dtau/dv, dtau/da (= M)
    bptt        backpropagation through time: 10 gradient steps on an open-loop torque
                sequence over a 50-step rollout, timed as one solve
    ik          differentiable IK on G1's hands and feet: 20 unrolled damped-least-squares
                iterations, then the gradient of a loss on the result w.r.t. the targets

Every library runs the same math (integrator, controller, solver, loss) on its own fastest
path, in its own process: one run of this script times one library. Each cell's outputs are
saved next to the CSV, and ``--check DIR`` compares every library's outputs with Articulus's.

    PYTHONPATH=build-prebuilt-pinocchio/python python3 scripts/benchmarks/problem_benchmark.py \\
        --library frax --precision float --device both --out results/
    python3 scripts/benchmarks/problem_benchmark.py --check results/
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
import time
from pathlib import Path

LIBRARIES = ("articulus", "grid", "frax", "bard")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--library", choices=LIBRARIES)
    parser.add_argument("--problems", nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--robots", nargs="+", type=int, default=None)
    parser.add_argument("--precision", choices=("float", "double"), default="float")
    parser.add_argument("--device", choices=("cpu", "cuda", "both"), default="both")
    parser.add_argument("--min-time", type=float, default=2.0,
                        help="time each cell for at least this many seconds (after one warmup)")
    parser.add_argument("--max-iterations", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--trajopt-io", choices=("host", "device"), default="host",
                        help="trajopt_fd/trajopt_id on CUDA: from host inputs to host outputs, or "
                             "on inputs already on the device with the results left there "
                             "(mode device-resident)")
    parser.add_argument("--cuda-graphs", choices=("on", "off"), default="on",
                        help="torch libraries on CUDA: replay each cell as a CUDA graph (frax "
                             "compiles its whole cell anyway); the CSV's mode column says which")
    parser.add_argument("--articulus-cpu", choices=("native", "torch"), default="native",
                        help="Articulus's CPU bptt and ik: on articulus.batch with hand-written "
                             "backward passes, or on articulus.torch with autograd (the row "
                             "'Articulus torch-CPU')")
    parser.add_argument("--out", help="directory for the CSV rows and the outputs")
    parser.add_argument("--check", metavar="DIR", help="compare the outputs saved in DIR")
    return parser.parse_args()


def configure_environment(library: str) -> None:
    """Single-threaded CPU backends, set before the frameworks are imported."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    if library == "frax":
        os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false "
                              "--xla_cpu_scheduler_type=CPU_SCHEDULER_TYPE_MEMORY_OPTIMIZED")
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        # Without preallocation the allocator grows its pool piece by piece under a cap of 75%
        # of the card, and a large scratch buffer then finds no room under the cap (G1
        # trajopt_fd at 4096 robots: 3.9 GiB, out of memory with 0.05 GiB in use); the torch
        # libraries may use the whole card.
        os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")
        # frax's own advice on GPU: the default matmul precision is TF32 there.
        os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "float32")
    if library == "grid":
        os.environ.setdefault("GRID_RBD_QUIET", "1")
        # GRiD reads ATen's C++ standard from torch's API include directory only; a system
        # torch keeps ATen elsewhere, so the detection falls back to C++17 and the build fails.
        os.environ.setdefault("GRID_RBD_CXX_STD", "c++20")
        # And a system glog must be told how it is consumed, or torch's headers do not build.
        os.environ.setdefault("NVCC_APPEND_FLAGS", "-DGLOG_USE_GLOG_EXPORT")


def time_cell(run, min_time: float, max_iterations: int) -> tuple[float, int, object]:
    """Seconds per run (mean), after one untimed warmup run (compiles, caches)."""
    result = run()
    iterations, start = 0, time.perf_counter()
    while True:
        result = run()
        iterations += 1
        elapsed = time.perf_counter() - start
        if elapsed >= min_time or iterations >= max_iterations:
            return elapsed / iterations, iterations, result


def main():
    args = parse_args()
    if args.check:
        from problems.check import check_directory
        sys.exit(check_directory(args.check))
    if not args.library or not args.out:
        sys.exit("--library and --out are required (or --check DIR)")
    configure_environment(args.library)

    import numpy as np
    import articulus
    from problems import spec

    if args.library == "frax":
        from problems import frax_impl as impl
    else:
        from problems import torch_impl as impl
        import torch
        torch.set_num_threads(1)
        # GRiD's torch ops and Bard's TorchScript copy between the host and the device inside
        # every call, which no CUDA graph can capture, and a failed capture can leave the
        # context unusable.
        impl.Problem.graphs = args.cuda_graphs == "on" and args.library not in ("grid", "bard")
    from problems import native_impl

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / f"{args.library}-{args.precision}.csv"
    new_file = not csv_path.exists()
    handle = open(csv_path, "a", newline="")
    writer = csv.writer(handle)
    if new_file:
        writer.writerow(["family", "model", "pose", "precision", "scenario", "backend", "robots",
                         "algorithm", "mode", "ns_per_batch", "ns_per_robot", "checksum"])
    devices = ("cpu", "cuda") if args.device == "both" else (args.device,)
    problems = args.problems or spec.PROBLEMS
    for problem in problems:
        for model_name in args.models or spec.problem_models(problem):
            if model_name not in spec.problem_models(problem):
                continue
            info = spec.model_info(articulus, model_name)
            for device in devices:
                for robots in args.robots or spec.ROBOTS:
                    inputs = spec.make_inputs(articulus, problem, model_name, robots, args.seed)
                    try:
                        cell = make_cell(args.library, impl, native_impl, problem, model_name,
                                         robots, args.precision, device, inputs, info,
                                         args.trajopt_io == "device", args.articulus_cpu)
                    except NotSupported as reason:
                        print(f"SKIP {args.library} {problem} {model_name} {device}: {reason}",
                              flush=True)
                        break
                    try:
                        seconds, iterations, result = time_cell(cell.run, args.min_time,
                                                                args.max_iterations)
                    except Exception as error:
                        if not out_of_memory(error):
                            raise
                        # Larger batches would not fit either; the row says where it stopped.
                        print(f"OOM {args.library} {problem} {model_name} {device} "
                              f"precision={args.precision} robots={robots}", flush=True)
                        writer.writerow(["problems", model_name, "random", args.precision, problem,
                                         f"{cell.lib.name}-{device.upper()}", robots, problem,
                                         "oom", "", "", ""])
                        handle.flush()
                        del cell
                        break
                    backend = f"{cell.lib.name}-{device.upper()}"
                    writer.writerow(["problems", model_name, "random", args.precision, problem,
                                     backend, robots, problem, cell_mode(cell),
                                     f"{seconds * 1e9:.10g}", f"{seconds * 1e9 / robots:.10g}", ""])
                    handle.flush()
                    suffix = "-resident" if cell_mode(cell) == "device-resident" else ""
                    np.savez(out / f"{problem}-{model_name}-{args.precision}-{robots}-{backend}"
                             f"{suffix}.npz", **cell.outputs(result))
                    print(f"RESULT problem={problem} model={model_name} backend={backend} "
                          f"precision={args.precision} robots={robots} iterations={iterations} "
                          f"ms={seconds * 1e3:.4f} us_per_robot={seconds * 1e6 / robots:.4f}",
                          flush=True)
                    del cell


class NotSupported(Exception):
    pass


def out_of_memory(error: Exception) -> bool:
    """A device allocation failure, from JAX (XLA) or PyTorch."""
    text = f"{type(error).__name__}: {error}"
    return any(mark in text for mark in ("RESOURCE_EXHAUSTED", "OutOfMemoryError", "out of memory",
                                         "allocation failure"))


def cell_mode(cell) -> str:
    return getattr(cell, "mode", "end-to-end")


def make_cell(library, impl, native_impl, problem, model_name, robots, precision, device,
              inputs, info, resident=False, articulus_cpu="native"):
    if library == "bard" and problem in ("trajopt_fd", "trajopt_id", "bptt"):
        raise NotSupported("Bard's autograd does not differentiate ABA or RNEA with respect to q")
    if problem in ("trajopt_fd", "trajopt_id"):
        return native_impl.make_trajopt(library, problem, model_name, robots, precision, device,
                                        inputs, NotSupported, resident)
    if library == "grid" and device == "cpu":
        raise NotSupported("GRiD runs on CUDA only")
    if problem == "sim_dr" and library in ("grid", "bard"):
        raise NotSupported("one inertia table per model, shared by every robot of a batch")
    if library == "articulus" and problem == "sim" and device == "cpu":
        return native_impl.ArticulusSimdSimulation(model_name, robots, precision, inputs, info)
    if library == "articulus" and problem == "sim_dr" and device == "cpu":
        return native_impl.ArticulusSimdSimulation(model_name, robots, precision, inputs, info)
    if library == "articulus" and device == "cpu" and articulus_cpu == "native":
        native = {"bptt": native_impl.ArticulusSimdBptt,
                  "ik": native_impl.ArticulusSimdInverseKinematics}[problem]
        return native(model_name, robots, precision, inputs, info)
    lib = impl.LIBRARIES[library](model_name, robots, precision, device, ik=problem == "ik")
    if library == "articulus" and device == "cpu":
        lib.name = "Articulus torch"
    return impl.PROBLEMS[problem](lib, inputs, info)


if __name__ == "__main__":
    main()
