#!/usr/bin/env python3
"""Time the other rigid-body libraries (frax, Bard, GRiD) on the published benchmark set.

One process times one library on one device, precision and thread count (JAX and PyTorch fix
their precision and threading per process):

    cross_library.py --library frax --device cpu --precision double --threads 8 --csv OUT.csv

Every library loads the same URDFs as the C++ benchmarks (scripts/benchmarks/strip_mimic.py),
runs the same models (panda, panda-mimic where the library has mimic joints, and go2, g1,
talos with fixed and floating base), poses ("nominal": the neutral configuration, Go2
standing, with deterministic v, a, tau; "random": every robot its own random state) and batch
sizes, and writes rows in the C++ executables' CSV schema (family, model, pose, ...) so that
make_tables.py joins them with the Articulus rows of the C++ run. Articulus itself is not timed
here: its rows come from run_benchmarks.sh.

Every row times the library's own fastest path for that quantity (see adapters/*.py and the
capability table in docs/benchmarks/methodology.md): a native function, or the framework's
autodiff of one (JAX jvp/vjp/jacfwd, torch.func), or a library matrix and a matvec. Rows a
library cannot produce are left out. "compute" keeps inputs and outputs where the library
computes (host memory on CPU, device memory on GPU); "end-to-end" on GPU starts from host
arrays and ends with host arrays.

Before timing, every row's output is compared with Articulus's (untimed; the Python batch API
in double precision) wherever the two conventions convert exactly: the nominal pose of every
model for the values, and the nominal pose of the fixed-base models for the derivatives and
products. A mismatch stops the run in double; in float it is logged (status=mismatch) and the
row is still timed, since float32 can fall outside the tolerance on ill-conditioned models.
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CSV_FIELDS, import_articulus, load_model  # noqa: E402

# (URDF key in common.URDFS, floating base)
VARIANTS = {
    "panda": ("panda", False),
    "panda-mimic": ("panda-mimic", False),
    "go2": ("go2", False),
    "go2-floating": ("go2", True),
    "g1": ("g1", False),
    "g1-floating": ("g1", True),
    "talos": ("talos", False),
    "talos-floating": ("talos", True),
}
ROBOTS = (1, 16, 64, 128, 200, 512, 1024, 2000, 4096)
# The family of every row, as in the C++ benchmarks.
FAMILIES = {
    "RNEA": "dynamics", "ABA": "dynamics", "CRBA": "dynamics",
    "RNEA-deriv": "derivatives", "ABA-deriv": "derivatives", "Minv": "derivatives",
    "RNEA-jvp": "jvp", "ABA-jvp": "jvp", "M-matvec": "jvp", "Minv-matvec": "jvp",
    "RNEA-vjp": "vjp", "ABA-vjp": "vjp", "M-matvec-vjp": "vjp", "Minv-matvec-vjp": "vjp",
    "AG": "centroidal", "CMM": "centroidal",
}
TOLERANCES = {"float": (2.0e-3, 2.0e-3), "double": (1.0e-7, 1.0e-8)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--library",
        choices=("articulus", "articulus-torch", "articulus-jax", "pinocchio", "frax", "bard", "grid"),
        required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--precision", choices=("float", "double"), required=True)
    parser.add_argument("--threads", type=int, default=1,
                        help="CPU threads (the caller pins the process to as many cores)")
    parser.add_argument("--frax-cpu-mode", choices=("shard", "intra"), default="shard",
                        help="frax on several CPU threads: the batch split over that many JAX "
                        "host devices, or one device with XLA's intra-op threads")
    parser.add_argument("--models", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    parser.add_argument("--poses", nargs="+", default=["nominal", "random"],
                        choices=("nominal", "random"))
    parser.add_argument("--robots", nargs="+", type=int, default=list(ROBOTS))
    parser.add_argument("--rows", nargs="+", default=list(FAMILIES), choices=list(FAMILIES))
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--sample-ms", type=float, default=2.0)
    parser.add_argument("--warmup-ms", type=float, default=10.0)
    parser.add_argument("--max-call-s", type=float, default=4.0,
                        help="a row whose call takes longer is timed from one call, and its "
                        "larger batch sizes are skipped")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--no-check", action="store_true", help="skip the output checks")
    parser.add_argument("--csv", help="also write the rows to this CSV file")
    args = parser.parse_args()
    if args.device == "cuda" and args.threads != 1:
        parser.error("--threads applies to --device cpu only")
    return args


# ---- states --------------------------------------------------------------------------------


@dataclass
class States:
    """Batch-first float64 inputs in Articulus's layout, and the tangents and cotangents every
    product row uses (the same for every robot)."""

    q: np.ndarray
    v: np.ndarray
    a: np.ndarray
    tau: np.ndarray
    direction: np.ndarray = field(init=False)   # dq, dv, da, dtau, x and every cotangent

    def __post_init__(self):
        nv = self.v.shape[1]
        one = 0.1 + 0.07 * (np.arange(nv) % 11)
        self.direction = np.ascontiguousarray(np.repeat(one[None, :], self.v.shape[0], axis=0))


def go2_standing(articulus, model) -> np.ndarray:
    """The C++ benchmarks' Go2 standing pose (benchmarks/support/state.hpp)."""
    q = np.zeros(model.nq)
    if model.nq != model.nv:            # floating base: identity orientation, base height
        q[0] = 1.0
        q[6] = 0.35
    for leg in ("FL", "FR", "RL", "RR"):
        for joint, value in (("hip", 0.0), ("thigh", 0.8), ("calf", -1.5)):
            body = model.body_index(f"{leg}_{joint}")
            q[model.q_index[body]] = value
    return q


def make_states(articulus, model, robot: str, pose: str, robots: int, seed: int) -> States:
    """"nominal": one configuration for every robot and the C++ benchmarks' deterministic v, a,
    tau; "random": every robot its own random valid configuration and v, a, tau in [-1, 1]."""
    nv = model.nv
    if pose == "nominal":
        q0 = go2_standing(articulus, model) if robot == "go2" else np.asarray(
            articulus.neutral(model), dtype=np.float64)
        q = np.repeat(q0[None, :], robots, axis=0)
        index = np.arange(robots)[:, None]
        coordinate = np.arange(1, nv + 1)[None, :]
        s = (index % 1024 + 1) / 1025.0
        v = 0.2 * np.cos(coordinate * 0.4 - s)
        a = 0.1 * np.sin(coordinate * 0.3 + s)
        tau = 0.15 * np.cos(coordinate * 0.2 + s)
    else:
        q = np.stack([np.asarray(articulus.random_configuration(model, seed=seed * 100003 + r),
                                 dtype=np.float64) for r in range(robots)])
        rng = np.random.default_rng([seed, robots])
        v, a, tau = (rng.uniform(-1.0, 1.0, size=(robots, nv)) for _ in range(3))
    return States(*(np.ascontiguousarray(x, dtype=np.float64) for x in (q, v, a, tau)))


# ---- Articulus reference ---------------------------------------------------------------------


def articulus_reference(articulus, model, states: States, row: str) -> np.ndarray:
    """Articulus's output of `row` that the adapters return for the checks (double precision)."""
    b = articulus.batch
    workspace = b.BatchWorkspace(model, states.q.shape[0], threads=1)
    q, v, a, tau, d = states.q, states.v, states.a, states.tau, states.direction
    if row == "RNEA":
        return b.rnea(workspace, q, v, a)
    if row == "ABA":
        return b.aba(workspace, q, v, tau)
    if row == "CRBA":
        return b.crba(workspace, q)
    if row == "Minv":
        return b.inverse_mass_matrix(workspace, q)
    if row == "AG":
        return b.centroidal_map(workspace, q)
    if row == "CMM":
        return b.centroidal_momentum(workspace, q, v)
    if row == "RNEA-deriv":
        return b.rnea_derivatives(workspace, q, v, a)[0]           # dtau/dq
    if row == "ABA-deriv":
        return b.aba_derivatives(workspace, q, v, tau)[0]           # da/dq
    if row == "RNEA-jvp":
        return b.rnea_jvp(workspace, q, v, a, d, d, d)[1]
    if row == "ABA-jvp":
        return b.aba_jvp(workspace, q, v, tau, d, d, d)[1]
    if row == "M-matvec":
        return b.mass_matvec(workspace, q, d)
    if row == "Minv-matvec":
        return b.inverse_mass_matvec(workspace, q, d)
    if row == "RNEA-vjp":
        return b.rnea_vjp(workspace, q, v, a, d)[1]                 # q_bar
    if row == "ABA-vjp":
        return b.aba_vjp(workspace, q, v, tau, d)[2]                # q_bar
    if row == "M-matvec-vjp":
        return b.mass_matvec_vjp(workspace, q, d, d)[1]             # q_bar
    if row == "Minv-matvec-vjp":
        return b.inverse_mass_matvec_vjp(workspace, q, d, d)[1]     # q_bar
    raise ValueError(row)


# ---- timing and output ------------------------------------------------------------------------


GPU_WARM_SECONDS = 0.2


def time_samples(call: Callable[[], object], sync: Callable[[], None], samples: int,
                 sample_ms: float, warmup_ms: float, max_call_s: float = float("inf"),
                 min_warmup_s: float = 0.0) -> float:
    """Seconds per call: at least `max(warmup_ms * 1e-3, min_warmup_s)` of untimed calls
    (ramping idle GPU clocks when `min_warmup_s > 0`), then the median of `samples` samples
    of about `sample_ms` each (matching the C++ benchmarks' timing). `sync` waits for the last
    call. The first call (which compiles) is untimed; a second call longer than `max_call_s`
    is the measurement."""
    import time

    def run(calls: int) -> float:
        start = time.perf_counter()
        for _ in range(calls):
            call()
        sync()
        return time.perf_counter() - start

    run(1)
    first = run(1)
    if first > max_call_s:
        return first
    warmup_target = max(warmup_ms * 1e-3, min_warmup_s)
    warm_elapsed = 0.0
    per_call = first
    while warm_elapsed < warmup_target:
        remaining = warmup_target - warm_elapsed
        step = max(1, int(remaining / max(per_call, 1e-9) + 0.5))
        # Cap each warmup step so a slow call cannot overshoot wildly if clocks ramp mid-step.
        step = min(step, max(1, int(0.05 / max(per_call, 1e-9))))
        dt = run(step)
        warm_elapsed += dt
        per_call = dt / step
    calls = max(1, int(sample_ms * 1e-3 / max(per_call, 1e-9) + 0.5))
    return float(np.median([run(calls) / calls for _ in range(samples)]))


class Rows:
    """Prints a RESULT line per row and writes the C++ CSV schema."""

    def __init__(self, path: str | None):
        import csv

        self.handle = open(path, "w", newline="") if path else None
        self.writer = csv.writer(self.handle) if self.handle else None
        if self.writer:
            self.writer.writerow(CSV_FIELDS)

    def record(self, model: str, pose: str, precision: str, backend: str, robots: int,
               row: str, mode: str, seconds: float) -> None:
        ns = seconds * 1e9
        print(f"RESULT model={model} pose={pose} precision={precision} backend={backend} "
              f"robots={robots} row={row} mode={mode} ns_per_robot={ns / robots:.1f}", flush=True)
        if self.writer:
            self.writer.writerow([FAMILIES[row], model, pose, precision, "", backend, robots, row,
                                  mode, f"{ns:.10g}", f"{ns / robots:.10g}", ""])
            self.handle.flush()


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


def host_memory_fits(
    base: tuple[int, int] | None,
    robots: int,
    next_robots: int,
    previous: tuple[int, int] | None,
    cum_retained: int,
) -> tuple[bool, tuple[int, int] | None, int]:
    """Whether `next_robots` of this row is expected to fit in host RAM without triggering the
    Linux OOM killer (which kills the process with SIGKILL rather than raising in Python).

    Tracks both peak resident memory (`VmHWM`) and swap growth (`VmSwap`), plus memory retained
    across batches of this row so reused allocator arenas do not hide the per-robot slope.
    """
    if base is None:
        return True, previous, cum_retained
    hwm = _proc_kib("/proc/self/status", "VmHWM")
    rss = _proc_kib("/proc/self/status", "VmRSS")
    vmswap = _proc_kib("/proc/self/status", "VmSwap")
    available = _proc_kib("/proc/meminfo", "MemAvailable")
    mem_total = _proc_kib("/proc/meminfo", "MemTotal")
    if None in (hwm, rss, vmswap, available, mem_total):
        return True, previous, cum_retained
    base_rss, base_swap = base
    swap_delta = max(vmswap - base_swap, 0)
    growth = max(hwm - base_rss, 0) + swap_delta
    retained = max((rss + vmswap) - (base_rss + base_swap), 0)
    footprint = cum_retained + growth
    new_retained = cum_retained + retained
    # Already spilled >1 GiB into swap during this single row: doubling the batch will thrash/OOM.
    if swap_delta > 1024 * 1024:
        return False, (robots, footprint), new_retained
    # Already pushed past 80% of physical RAM with a nontrivial spike from this row.
    if growth > 256 * 1024 and hwm > 0.80 * mem_total:
        return False, (robots, footprint), new_retained
    if previous is None or robots <= previous[0]:
        return True, (robots, footprint), new_retained
    if growth >= 512 * 1024:
        slope = max(footprint - previous[1], 0) / (robots - previous[0])
        predicted_footprint = footprint + slope * (next_robots - robots)
        extra_needed = max(predicted_footprint - new_retained, 0)
        if extra_needed > 0.80 * available:
            return False, (robots, footprint), new_retained
    return True, (robots, footprint), new_retained


def compare(label: str, expected: np.ndarray, actual: np.ndarray, precision: str) -> None:
    expected = np.asarray(expected, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    if expected.shape != actual.shape:
        raise RuntimeError(f"{label}: shape {actual.shape}, Articulus {expected.shape}")
    rtol, atol = TOLERANCES[precision]
    scale = max(1.0, float(np.max(np.abs(expected))))
    difference = float(np.max(np.abs(expected - actual)))
    ok = np.allclose(actual, expected, rtol=rtol, atol=atol * scale)
    print(f"CHECK {label} max_abs_diff={difference:.3g} status={'ok' if ok else 'mismatch'}",
          flush=True)
    if not ok and precision == "double":
        raise RuntimeError(f"{label}: differs from Articulus (max |difference| {difference:g})")


# ---- main ------------------------------------------------------------------------------------


def configure_threads(args) -> None:
    """Thread settings that must precede the framework's import."""
    threads = str(args.threads)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")
    if args.library == "frax":
        flags = ["--xla_cpu_scheduler_type=CPU_SCHEDULER_TYPE_MEMORY_OPTIMIZED"]
        if args.device == "cpu" and args.threads > 1 and args.frax_cpu_mode == "shard":
            flags += ["--xla_cpu_multi_thread_eigen=false",
                      f"--xla_force_host_platform_device_count={threads}"]
        elif args.device == "cpu" and args.threads > 1:
            # XLA's intra-op threads use the cores the process is pinned to.
            flags += ["--xla_cpu_multi_thread_eigen=true"]
        else:
            flags += ["--xla_cpu_multi_thread_eigen=false"]
        os.environ["XLA_FLAGS"] = " ".join(flags)
        if args.device == "cpu":
            os.environ["JAX_PLATFORMS"] = "cpu"
        # TF32 matmuls on the GPU otherwise (frax recommends it).
        os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "float32")
    if args.library == "articulus-jax":
        if args.device == "cpu":
            os.environ["JAX_PLATFORMS"] = "cpu"
        else:
            os.environ.setdefault(
                "XLA_FLAGS",
                "--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUDNN,CUSTOM_CALL,CONDITIONAL",
            )
    os.environ["OMP_NUM_THREADS"] = threads
    os.environ["MKL_NUM_THREADS"] = threads


def backend_name(args) -> str:
    if args.library == "articulus":
        if args.device == "cuda":
            return f"Python-CUDA-{'f32' if args.precision == 'float' else 'f64'}"
        return "Python-SIMD" if args.threads == 1 else f"Python-SIMD-{args.threads}T"
    if args.library == "articulus-torch":
        if args.device == "cuda":
            return f"torch-CUDA-{'f32' if args.precision == 'float' else 'f64'}"
        return "torch-CPU" if args.threads == 1 else f"torch-CPU-{args.threads}T"
    if args.library == "articulus-jax":
        if args.device == "cuda":
            return f"jax-CUDA-{'f32' if args.precision == 'float' else 'f64'}"
        return "jax-CPU" if args.threads == 1 else f"jax-CPU-{args.threads}T"
    if args.library == "pinocchio":
        return "Pinocchio-Python" if args.threads == 1 else f"Pinocchio-Python-{args.threads}T"
    library = {"frax": "frax", "bard": "Bard", "grid": "GRiD"}[args.library]
    if args.device == "cuda":
        return f"{library}-CUDA-{'f32' if args.precision == 'float' else 'f64'}"
    return f"{library}-CPU" if args.threads == 1 else f"{library}-CPU-{args.threads}T"


def main() -> None:
    args = parse_args()
    configure_threads(args)
    articulus = import_articulus()
    if args.library in ("articulus", "articulus-torch"):
        from adapters.articulus_adapter import Adapter
    elif args.library == "articulus-jax":
        from adapters.articulus_jax_adapter import Adapter
    elif args.library == "pinocchio":
        from adapters.pinocchio_adapter import Adapter
    elif args.library == "frax":
        from adapters.frax_adapter import Adapter
    elif args.library == "bard":
        from adapters.bard_adapter import Adapter
    else:
        from adapters.grid_adapter import Adapter
    adapter = Adapter(args)
    rows_out = Rows(args.csv)
    backend = backend_name(args)
    for variant in args.models:
        urdf, floating = VARIANTS[variant]
        if not adapter.supports(variant):
            print(f"SKIP {variant}: {args.library} has no mimic joints", flush=True)
            continue
        robot = variant.split("-")[0]
        model = load_model(articulus, urdf, "double", floating_base=floating)
        loaded = adapter.load(variant, urdf, floating, model, max(args.robots))
        # Per-variant batch caps from host-memory predictions so the second pose ("random") does
        # not retry a batch size that "nominal" already determined would OOM.
        mem_cap: dict[str, int] = {}
        for pose in args.poses:
            pose_name = ("standing" if robot == "go2" else "neutral") if pose == "nominal" \
                else "random"
            over_budget: set[str] = set()
            failed: set[str] = set()
            mem_prev: dict[str, tuple[int, int]] = {}
            mem_retained: dict[str, int] = {}
            for index, robots in enumerate(args.robots):
                states = make_states(articulus, model, robot, pose, robots, args.seed)
                try:
                    ops = loaded.operations(states)
                except Exception as error:
                    if not out_of_memory(error):
                        raise
                    print(f"SKIP {args.library} {variant} {pose_name} {args.device} "
                          f"{args.precision} robots={robots}: out of memory during setup: "
                          f"{str(error).splitlines()[0][:160]}", flush=True)
                    del states
                    gc.collect()
                    if args.device == "cuda" and hasattr(adapter, "release"):
                        adapter.release()
                    break
                for row in list(ops):
                    operation = ops.pop(row)
                    if (row not in args.rows or row in over_budget or row in failed
                            or robots >= mem_cap.get(row, 1 << 60)):
                        del operation
                        continue
                    label = (f"{args.library} {variant} {pose_name} {args.device} "
                             f"{args.precision} robots={robots} {row}")
                    checkable = pose == "nominal" and (
                        not floating or FAMILIES[row] in ("dynamics", "centroidal")
                        or row == "Minv")
                    base_mem = reset_peak_memory()
                    try:
                        try:
                            operation.compute()
                            operation.sync()
                        except Exception as error:   # the library cannot compute this row here
                            failed.add(row)
                            print(f"SKIP {label}: {type(error).__name__}: "
                                  f"{str(error).splitlines()[0][:160]}", flush=True)
                            continue
                        try:
                            if not args.no_check and checkable and operation.result is not None:
                                compare(label, articulus_reference(articulus, model, states, row),
                                        operation.result(), args.precision)
                            gpu_warm = GPU_WARM_SECONDS if args.device == "cuda" else 0.0
                            seconds = time_samples(operation.compute, operation.sync, args.samples,
                                                   args.sample_ms, args.warmup_ms, args.max_call_s,
                                                   min_warmup_s=gpu_warm)
                            rows_out.record(variant, pose_name, args.precision, backend, robots,
                                            row, "compute", seconds)
                            if seconds > args.max_call_s:
                                over_budget.add(row)
                                print(f"SKIP {label}: {seconds:.1f} s per call, larger batches "
                                      "skipped", flush=True)
                            if operation.end_to_end is not None:
                                seconds = time_samples(operation.end_to_end, operation.sync,
                                                       args.samples, args.sample_ms,
                                                       args.warmup_ms, args.max_call_s,
                                                       min_warmup_s=0.0)
                                rows_out.record(variant, pose_name, args.precision, backend,
                                                robots, row, "end-to-end", seconds)
                        except Exception as error:
                            if not out_of_memory(error):
                                raise
                            failed.add(row)
                            print(f"SKIP {label}: out of memory: "
                                  f"{str(error).splitlines()[0][:160]}", flush=True)
                        if (row not in over_budget and row not in failed
                                and index + 1 < len(args.robots)):
                            next_robots = args.robots[index + 1]
                            fits, prev, ret = host_memory_fits(
                                base_mem, robots, next_robots, mem_prev.get(row),
                                mem_retained.get(row, 0))
                            if prev is not None:
                                mem_prev[row] = prev
                            mem_retained[row] = ret
                            if not fits:
                                mem_cap[row] = min(mem_cap.get(row, next_robots), next_robots)
                                over_budget.add(row)
                                print(f"SKIP {label}: robots={next_robots} would not fit in host "
                                      "memory, larger batches skipped", flush=True)
                    finally:
                        del operation
                        if args.device == "cuda" and hasattr(adapter, "release"):
                            gc.collect()
                            adapter.release()
                del ops, states
                if args.device == "cuda" and hasattr(adapter, "release"):
                    gc.collect()
                    adapter.release()
        del loaded
        gc.collect()
        if hasattr(adapter, "release_model"):
            adapter.release_model()
        if hasattr(adapter, "release"):
            adapter.release()


if __name__ == "__main__":
    main()
