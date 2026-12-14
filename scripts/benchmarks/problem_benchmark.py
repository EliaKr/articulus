#!/usr/bin/env python3
"""Whole-problem benchmarks: Articulus, Pinocchio, frax, Bard and GRiD solving the same problems.

Seven problems (problems/spec.py has every constant) on Panda, Go2, G1 and Talos, at the spec's
batch sizes (1-4096 robots):

    sim           fixed-base simulation: PD control, semi-implicit Euler, 200 steps of 1 ms
    sim_contacts  the same on a floating base standing on its feet (constrained dynamics with
                  a Baumgarte velocity term; Go2, G1, Talos)
    sim_dr        the fixed-base simulation with per-robot inertias (domain randomization)
    trajopt_fd    one trajectory-optimization iteration on forward dynamics: a, da/dq, da/dv,
                  da/dtau at every knot (batch = knots)
    trajopt_id    the same on inverse dynamics: tau, dtau/dq, dtau/dv, dtau/da (= M)
    bptt          backpropagation through time on a fixed base: 10 gradient steps on an
                  open-loop control sequence over a 50-step rollout, timed as one solve
    ik            differentiable IK: 20 unrolled damped-least-squares iterations to the robot's
                  end-effector targets, then the gradient of a loss on the result w.r.t. them

One process times one (library, device, precision, threads[, scheme]) for every problem, model
and batch size, each library on its own fastest path. Backends: Articulus SIMD / SIMD-<N>T
(articulus.batch) and CPU / CPU-<N>T (the scalar algorithms looped over the robots,
--scheme loop), CUDA-f32 / CUDA-f64; Pinocchio / Pinocchio-<N>T; frax-CPU[-<N>T], frax-CUDA-*,
Bard-*, GRiD-CUDA-*. CPU rows are mode "compute"; CUDA rows "compute" (inputs resident, results
left on the device) and "end-to-end" (host inputs to host outputs). The outputs of the batch
sizes in --save-robots are saved next to the CSV, and ``--check DIR`` compares every backend's
with Articulus's (double).

    PYTHONPATH=build/python python3 scripts/benchmarks/problem_benchmark.py \\
        --library articulus --device cpu --threads 8 --out results/
    python3 scripts/benchmarks/problem_benchmark.py --check results/
"""

from __future__ import annotations

import argparse
import csv
import gc
import os
import sys
from pathlib import Path

LIBRARIES = ("articulus", "articulus-jax", "pinocchio", "frax", "bard", "grid")
CSV_FIELDS = ("family", "model", "pose", "precision", "scenario", "backend", "robots",
              "algorithm", "mode", "ns_per_batch", "ns_per_robot", "checksum")


def parse_args():
    from problems import spec
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--library", choices=LIBRARIES)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--precision", choices=("float", "double"), default="double")
    parser.add_argument("--threads", type=int, default=1,
                        help="CPU threads (the caller pins the process to as many cores)")
    parser.add_argument("--scheme", choices=("simd", "loop"), default="simd",
                        help="Articulus on the CPU: packed SIMD (articulus.batch) or the scalar "
                        "algorithms looped over the robots (the benchmarks' _articulus_loops)")
    parser.add_argument("--problems", nargs="+", default=list(spec.PROBLEMS),
                        choices=spec.PROBLEMS)
    parser.add_argument("--models", nargs="+", default=list(spec.MODELS), choices=spec.MODELS)
    parser.add_argument("--tag", default="", help="suffix of the CSV name (one process per model)")
    parser.add_argument("--robots", nargs="+", type=int, default=list(spec.ROBOTS))
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--sample-ms", type=float, default=100.0)
    parser.add_argument("--warmup-ms", type=float, default=200.0)
    parser.add_argument("--max-call-s", type=float, default=10.0,
                        help="a cell whose call takes longer is timed from one call, and its "
                        "larger batch sizes are skipped")
    parser.add_argument("--save-robots", nargs="*", type=int, default=[1, 16, 200],
                        help="batch sizes whose outputs are saved for --check")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", help="directory for the CSV and the outputs")
    parser.add_argument("--check", metavar="DIR", help="compare the outputs saved under DIR")
    args = parser.parse_args()
    if args.check:
        return args
    if not args.library or not args.out:
        parser.error("--library and --out are required (or --check DIR)")
    if args.device == "cuda" and args.threads != 1:
        parser.error("--threads applies to --device cpu only")
    if args.scheme == "loop" and (args.library != "articulus" or args.device != "cpu"):
        parser.error("--scheme loop is Articulus on the CPU")
    return args


def configure_environment(args) -> None:
    """Thread and framework settings that must precede the frameworks' import."""
    threads = str(args.threads)
    os.environ["OMP_NUM_THREADS"] = threads
    os.environ["MKL_NUM_THREADS"] = threads
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    if args.library == "articulus-jax":
        if args.device == "cpu":
            os.environ["JAX_PLATFORMS"] = "cpu"
            if args.threads > 1:
                flags = ["--xla_cpu_multi_thread_eigen=false",
                         f"--xla_force_host_platform_device_count={threads}"]
                existing = os.environ.get("XLA_FLAGS", "").strip()
                os.environ["XLA_FLAGS"] = f"{existing} {' '.join(flags)}".strip()
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")
        os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "float32")
    if args.library == "frax":
        flags = ["--xla_cpu_multi_thread_eigen=false",
                 "--xla_cpu_scheduler_type=CPU_SCHEDULER_TYPE_MEMORY_OPTIMIZED"]
        if args.device == "cpu":
            os.environ["JAX_PLATFORMS"] = "cpu"
            if args.threads > 1:
                flags.append(f"--xla_force_host_platform_device_count={threads}")
        os.environ["XLA_FLAGS"] = " ".join(flags)
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        # Without preallocation the allocator grows its pool piece by piece under a cap of 75%
        # of the card, and a large scratch buffer then finds no room under the cap; the torch
        # libraries may use the whole card.
        os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")
        # frax's own advice on GPU: the default matmul precision is TF32 there.
        os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "float32")


def backend_name(args) -> str:
    if args.library == "articulus":
        if args.device == "cuda":
            return f"CUDA-{'f32' if args.precision == 'float' else 'f64'}"
        name = "SIMD" if args.scheme == "simd" else "CPU"
        return name if args.threads == 1 else f"{name}-{args.threads}T"
    if args.library == "articulus-jax":
        if args.device == "cuda":
            return f"JAX-CUDA-{'f32' if args.precision == 'float' else 'f64'}"
        return "JAX-CPU" if args.threads == 1 else f"JAX-CPU-{args.threads}T"
    if args.library == "pinocchio":
        return "Pinocchio" if args.threads == 1 else f"Pinocchio-{args.threads}T"
    library = {"frax": "frax", "bard": "Bard", "grid": "GRiD"}[args.library]
    if args.device == "cuda":
        return f"{library}-CUDA-{'f32' if args.precision == 'float' else 'f64'}"
    return f"{library}-CPU" if args.threads == 1 else f"{library}-CPU-{args.threads}T"


def unsupported(args, problem: str) -> str | None:
    """Why the library cannot run `problem` here, or None."""
    library, device = args.library, args.device
    if library == "grid" and device == "cpu":
        return "GRiD runs on CUDA only"
    if library == "pinocchio":
        if device == "cuda":
            return "Pinocchio runs on the CPU only"
        if problem in ("bptt", "ik"):
            return "Pinocchio's Python API has no autodiff (D7)"
        if args.threads > 1 and problem != "sim":
            return ("Pinocchio's bindings hold the GIL and its parallel API is forward dynamics "
                    "with one model per thread: threads only for sim")
    if problem == "sim_contacts" and library in ("frax", "bard", "grid"):
        return f"{library} has no contact dynamics"
    if problem == "sim_dr" and library in ("bard", "grid"):
        return "one inertia table per model, shared by every robot of a batch"
    if problem == "bptt" and library == "bard":
        return "Bard's reverse mode fails on its in-place updates"
    return None


def time_samples(call, samples: int, sample_ms: float, warmup_ms: float,
                 max_call_s: float) -> float:
    """Seconds per call (cross_library.py's timing): the first call (which compiles) untimed,
    `warmup_ms` of untimed calls, then the median of `samples` samples of about `sample_ms`
    each; a second call longer than `max_call_s` is the measurement."""
    import time

    import numpy as np

    def run(calls: int) -> float:
        start = time.perf_counter()
        for _ in range(calls):
            call()
        return time.perf_counter() - start

    run(1)
    first = run(1)
    if first > max_call_s:
        return first
    warmup_target = warmup_ms * 1e-3
    warm_elapsed = 0.0
    per_call = first
    while warm_elapsed < warmup_target:
        remaining = warmup_target - warm_elapsed
        step = max(1, int(remaining / max(per_call, 1e-9) + 0.5))
        step = min(step, max(1, int(0.05 / max(per_call, 1e-9))))
        dt = run(step)
        warm_elapsed += dt
        per_call = dt / step
    calls = max(1, int(sample_ms * 1e-3 / max(per_call, 1e-9) + 0.5))
    return float(np.median([run(calls) / calls for _ in range(samples)]))


def out_of_memory(error: Exception) -> bool:
    """A device allocation failure, from JAX (XLA) or PyTorch."""
    text = f"{type(error).__name__}: {error}"
    return any(mark in text for mark in ("RESOURCE_EXHAUSTED", "OutOfMemoryError", "out of memory",
                                         "allocation failure"))


def _proc_kib(path: str, key: str) -> int | None:
    try:
        with open(path) as handle:
            for line in handle:
                if line.startswith(key + ":"):
                    return int(line.split()[1])
    except OSError:
        pass
    return None


def reset_peak_memory() -> tuple[int, int] | None:
    """Resets this process's peak resident set (Linux) and returns (VmRSS, VmSwap) in KiB."""
    try:
        with open("/proc/self/clear_refs", "w") as handle:
            handle.write("5")
    except OSError:
        return None
    rss = _proc_kib("/proc/self/status", "VmRSS")
    swap = _proc_kib("/proc/self/status", "VmSwap")
    if rss is None or swap is None:
        return None
    return rss, swap


def host_memory_fits(base: tuple[int, int] | None, robots: int, next_robots: int,
                     previous: tuple[int, int] | None) -> tuple[bool, tuple[int, int] | None]:
    """Whether the next batch size fits in host memory without risking the OOM killer, and this
    batch's (robots, growth over `base`, taken before its cells) for the next call. The growth is
    extrapolated from its slope over the `previous` batch size: the first one also holds one-time
    costs (compilation, code generation), so alone it decides nothing."""
    if base is None:
        return True, None
    hwm = _proc_kib("/proc/self/status", "VmHWM")
    rss = _proc_kib("/proc/self/status", "VmRSS")
    vmswap = _proc_kib("/proc/self/status", "VmSwap")
    available = _proc_kib("/proc/meminfo", "MemAvailable")
    mem_total = _proc_kib("/proc/meminfo", "MemTotal")
    swap = _proc_kib("/proc/meminfo", "SwapFree")
    if None in (hwm, rss, vmswap, available, mem_total, swap):
        return True, None
    base_rss, base_swap = base
    swap_delta = max(vmswap - base_swap, 0)
    growth = max(hwm - base_rss, 0) + swap_delta
    if swap_delta > 1024 * 1024:
        return False, (robots, growth)
    if growth > 256 * 1024 and hwm > 0.80 * mem_total:
        return False, (robots, growth)
    if previous is None or robots <= previous[0]:
        return True, (robots, growth)
    slope = max(growth - previous[1], 0) / (robots - previous[0])
    needed = (base_rss + base_swap) + growth + slope * (next_robots - robots)
    now = rss + vmswap
    return needed < now + 0.8 * available + 0.25 * swap, (robots, growth)


def release_device_memory(args) -> None:
    """Frees what a model's cells held on the device (or in JAX's JIT cache) before the next."""
    gc.collect()
    if args.library in ("frax", "articulus-jax"):
        import jax
        if args.library == "articulus-jax":
            import articulus.jax as aj
            aj.clear_traced_objects_cache()
        jax.clear_caches()
        gc.collect()
    if args.library == "grid":
        from problems import torch_impl
        torch_impl.release_grid_handles()
        gc.collect()
    if args.device == "cuda" and args.library in ("articulus", "bard", "grid"):
        import torch
        torch.cuda.empty_cache()


def make_cells(args, problem, model_name, robots, inputs, info):
    """{mode: (cell, call)}: the timed callables of one problem instance."""
    from problems import native_impl, spec
    library, device, precision, threads = args.library, args.device, args.precision, args.threads
    floating = spec.floating_base(problem, model_name)
    trajopt = problem in ("trajopt_fd", "trajopt_id")
    if library == "pinocchio":
        from problems import pinocchio_impl
        cell = pinocchio_impl.make(problem, model_name, robots, threads, inputs, info)
        return {"compute": (cell, cell.run)}
    if library == "articulus" and device == "cpu":
        if trajopt:
            cell = native_impl.make_trajopt(library, problem, model_name, robots, precision,
                                            device, threads, args.scheme, inputs, False)
        else:
            cell = native_impl.SIMD_PROBLEMS[problem](problem, model_name, robots, precision,
                                                      threads, args.scheme, inputs, info)
        return {"compute": (cell, cell.run)}
    if library == "articulus-jax":
        from problems import jax_impl
        cell = jax_impl.make(problem, model_name, robots, precision, device, threads, inputs, info)
        modes = ("compute",) if device == "cpu" else ("compute", "end-to-end")
        return {mode: (cell, lambda mode=mode: cell.run(mode)) for mode in modes}
    if trajopt and library != "frax":
        cells = {}
        modes = ("compute",) if device == "cpu" else ("compute", "end-to-end")
        for mode in modes:
            cell = native_impl.make_trajopt(library, problem, model_name, robots, precision,
                                            device, threads, args.scheme, inputs,
                                            mode == "compute" and device == "cuda")
            cells[mode] = (cell, cell.run)
        return cells
    if library == "frax":
        from problems import frax_impl
        cell = frax_impl.make(problem, model_name, robots, precision, device, threads, inputs,
                              info)
    else:
        from problems import torch_impl
        lib = torch_impl.make_library(library, model_name, robots, precision, device, floating,
                                      info, problem)
        cell = torch_impl.PROBLEMS[problem](lib, inputs, info)
        # Enable CUDA graph capture per (library, problem) where capture is supported:
        # Articulus captures all problems; GRiD captures sim (and trajopt via GridTrajopt),
        # while its autograd backward (bptt, ik) hits cudaErrorStreamCaptureUnsupported;
        # Bard captures fixed-base sim, while its TorchScript JVP/IK fails capture.
        cell.graphs = (library == "articulus") or (problem == "sim")
    modes = ("compute",) if device == "cpu" else ("compute", "end-to-end")
    return {mode: (cell, lambda mode=mode: cell.run(mode)) for mode in modes}


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    args = parse_args()
    if args.check:
        from problems.check import check_directory
        sys.exit(check_directory(args.check))
    configure_environment(args)

    import numpy as np
    import articulus
    from problems import spec

    if args.library in ("articulus", "bard", "grid"):
        import torch
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)

    backend = backend_name(args)
    out = Path(args.out)
    (out / "outputs").mkdir(parents=True, exist_ok=True)
    name = f"{args.library}-{args.device}-{args.precision}-{args.threads}t"
    if args.scheme == "loop":
        name += "-loop"
    if args.tag:
        name += f"-{args.tag}"
    handle = open(out / f"{name}.csv", "w", newline="")
    writer = csv.writer(handle)
    writer.writerow(CSV_FIELDS)

    def record(problem, model_name, robots, mode, seconds):
        ns = "" if seconds is None else f"{seconds * 1e9:.10g}"
        per = "" if seconds is None else f"{seconds * 1e9 / robots:.10g}"
        writer.writerow(["problems", model_name, "random", args.precision, problem, backend,
                         robots, problem, mode, ns, per, ""])
        handle.flush()

    for problem in args.problems:
        reason = unsupported(args, problem)
        if reason:
            print(f"SKIP {backend} {problem}: {reason}", flush=True)
            continue
        for model_name in args.models:
            if model_name not in spec.problem_models(problem):
                continue
            info = spec.model_info(articulus, model_name, spec.floating_base(problem, model_name))
            previous = None
            for index, robots in enumerate(args.robots):
                base_kib = reset_peak_memory()
                inputs = spec.make_inputs(articulus, problem, model_name, robots, args.seed)
                label = f"{backend} {problem} {model_name} {args.precision} robots={robots}"
                try:
                    cells = make_cells(args, problem, model_name, robots, inputs, info)
                except Exception as error:
                    if out_of_memory(error):
                        print(f"OOM {label}", flush=True)
                        record(problem, model_name, robots, "oom", None)
                    elif isinstance(error, (NotImplementedError, RuntimeError)):
                        print(f"SKIP {label}: {type(error).__name__}: "
                              f"{str(error).splitlines()[0][:200]}", flush=True)
                    else:
                        raise
                    break
                stop = False
                for mode, (cell, call) in cells.items():
                    try:
                        seconds = time_samples(call, args.samples, args.sample_ms,
                                               args.warmup_ms, args.max_call_s)
                    except Exception as error:   # the library cannot run this cell
                        if out_of_memory(error):
                            print(f"OOM {label} {mode}", flush=True)
                            record(problem, model_name, robots, "oom", None)
                        else:
                            print(f"SKIP {label} {mode}: {type(error).__name__}: "
                                  f"{str(error).splitlines()[0][:200]}", flush=True)
                        stop = True
                        break
                    record(problem, model_name, robots, mode, seconds)
                    print(f"RESULT problem={problem} model={model_name} backend={backend} "
                          f"precision={args.precision} robots={robots} mode={mode} "
                          f"ms={seconds * 1e3:.4f} us_per_robot={seconds * 1e6 / robots:.4f}",
                          flush=True)
                    if mode == "compute" and robots in args.save_robots:
                        np.savez(out / "outputs" / f"{problem}-{model_name}-{args.precision}-"
                                 f"{robots}-{backend}.npz", **cell.outputs(call()))
                    if seconds > args.max_call_s:
                        print(f"BUDGET {label}: {seconds:.1f} s per call, larger batches "
                              "skipped", flush=True)
                        stop = True
                fits = True
                if not stop and index + 1 < len(args.robots):
                    fits, previous = host_memory_fits(base_kib, robots, args.robots[index + 1],
                                                      previous)
                if not fits:
                    print(f"BUDGET {label}: robots={args.robots[index + 1]} would not fit in "
                          "host memory, larger batches skipped", flush=True)
                    stop = True
                del cells, cell, call
                gc.collect()
                if stop:
                    break
            release_device_memory(args)


if __name__ == "__main__":
    main()
