#!/usr/bin/env python3
"""Run C++/CUDA whole-problem benchmarks (Articulus C++, Pinocchio C++, GRiD C++).

Generates exact canonical inputs via `problems.spec.make_inputs`, invokes the compiled C++/CUDA
problem executable (zero Python overhead during timing), optionally saves `.npz` outputs compatible
with `problem_benchmark.py --check`, and writes the exact `problem_benchmark.py` CSV schema.
"""

from __future__ import annotations

import argparse
import csv
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import import_articulus  # noqa: E402
from problems import spec  # noqa: E402

CSV_FIELDS = ("family", "model", "pose", "precision", "scenario", "backend", "robots",
              "algorithm", "mode", "ns_per_batch", "ns_per_robot", "checksum")
PINOCCHIO_PROBLEMS = ("sim", "sim_dr", "sim_contacts", "trajopt_fd", "trajopt_id")
GRID_PROBLEMS = ("sim", "trajopt_fd", "trajopt_id", "bptt", "ik")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--library", choices=("articulus", "pinocchio", "grid"), required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--scheme", choices=("simd", "loop"), default="simd",
                   help="Articulus CPU scheme: simd (SIMD-C++) or loop (CPU-C++)")
    p.add_argument("--precision", choices=("float", "double"), default="double")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--problems", nargs="+", default=list(spec.PROBLEMS), choices=list(spec.PROBLEMS))
    p.add_argument("--models", nargs="+", default=list(spec.MODELS), choices=list(spec.MODELS))
    p.add_argument("--robots", nargs="+", type=int, default=list(spec.ROBOTS))
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--sample-ms", type=float, default=5.0)
    p.add_argument("--warmup-ms", type=float, default=10.0)
    p.add_argument("--max-call-s", type=float, default=10.0)
    p.add_argument("--save-robots", nargs="*", type=int, default=[1, 16, 200])
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--build-dir", default=str(ROOT / "build-ninja"))
    p.add_argument("--tag", default="")
    p.add_argument("--out", required=True, help="output directory for CSV and outputs/*.npz")
    return p.parse_args()


def backend_name(args) -> str:
    if args.library == "articulus":
        if args.device == "cuda":
            return f"CUDA-C++-{'f32' if args.precision == 'float' else 'f64'}"
        base = "SIMD-C++" if args.scheme == "simd" else "CPU-C++"
        return base if args.threads == 1 else f"{base}-{args.threads}T"
    if args.library == "pinocchio":
        return "Pinocchio-C++" if args.threads == 1 else f"Pinocchio-C++-{args.threads}T"
    return f"GRiD-C++-CUDA-{'f32' if args.precision == 'float' else 'f64'}"


def write_arrays(path: Path, arrays: dict[str, np.ndarray]) -> None:
    with open(path, "wb") as fh:
        fh.write(struct.pack("<I", len(arrays)))
        for name, arr in arrays.items():
            raw = np.ascontiguousarray(arr, dtype=np.float64)
            nb = name.encode("utf-8")
            fh.write(struct.pack("<I", len(nb)))
            fh.write(nb)
            fh.write(struct.pack("<Q", raw.size))
            fh.write(raw.tobytes())


def read_arrays(path: Path) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    with open(path, "rb") as fh:
        (count,) = struct.unpack("<I", fh.read(4))
        for _ in range(count):
            (nlen,) = struct.unpack("<I", fh.read(4))
            name = fh.read(nlen).decode("utf-8")
            (elems,) = struct.unpack("<Q", fh.read(8))
            data = np.frombuffer(fh.read(elems * 8), dtype=np.float64).copy()
            out[name] = data
    return out


def write_sites(path: Path, model_name: str, sites) -> None:
    with open(path, "w") as fh:
        fh.write(f"{len(sites)}\n")
        for site in sites:
            body, placement = spec.site_placement(model_name, site)
            vals = " ".join(f"{x:.17g}" for x in placement.reshape(-1))
            fh.write(f"{spec.site_name(site)} {body} {vals}\n")


def reshape_outputs(problem: str, raw: dict[str, np.ndarray], robots: int,
                    info: spec.ModelInfo, n_sites: int, contact_dim: int) -> dict[str, np.ndarray]:
    if problem in ("sim", "sim_dr"):
        return {"q": raw["q"].reshape(robots, info.nq), "v": raw["v"].reshape(robots, info.nv)}
    if problem == "sim_contacts":
        return {"q": raw["q"].reshape(robots, info.nq), "v": raw["v"].reshape(robots, info.nv),
                "lambda": raw["lambda"].reshape(robots, contact_dim)}
    if problem in ("trajopt_fd", "trajopt_id"):
        nv = info.nv
        return {
            "x": raw["x"].reshape(robots, nv),
            "dq": raw["dq"].reshape(robots, nv, nv),
            "dv": raw["dv"].reshape(robots, nv, nv),
            "dx": raw["dx"].reshape(robots, nv, nv),
        }
    if problem == "bptt":
        nj = info.nv - info.jv
        return {"loss": raw["loss"].reshape(spec.BPTT_ITERATIONS),
                "u": raw["u"].reshape(robots, spec.BPTT_STEPS, nj)}
    if problem == "ik":
        return {
            "q": raw["q"].reshape(robots, info.nq),
            "grad_p": raw["grad_p"].reshape(robots, n_sites, 3),
            "grad_theta": raw["grad_theta"].reshape(robots, n_sites, 3),
        }
    raise ValueError(problem)


def main() -> None:
    args = parse_args()
    if args.library == "pinocchio" and (args.device != "cpu" or args.precision != "double"):
        raise SystemExit("Pinocchio C++ runs on CPU double only")
    if args.library == "grid" and args.device != "cuda":
        raise SystemExit("GRiD C++ runs on CUDA only")

    py_dir = Path(args.build_dir) / "python"
    if py_dir.is_dir() and str(py_dir) not in sys.path:
        sys.path.insert(0, str(py_dir))
    articulus = import_articulus()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir = out_dir / "outputs"
    if args.save_robots:
        outputs_dir.mkdir(parents=True, exist_ok=True)

    backend = backend_name(args)
    suffix = f"-{args.tag}" if args.tag else ""
    csv_path = out_dir / f"{backend}{suffix}.csv"
    save_set = set(args.save_robots)

    if args.library in ("articulus", "pinocchio") and args.device == "cpu":
        binary = Path(args.build_dir) / "articulus_problem_benchmarks"
    elif args.library == "articulus" and args.device == "cuda":
        binary = Path(args.build_dir) / "articulus_cuda_problem_benchmarks"
    else:
        binary = None  # handled by run_grid_cpp_problems.py

    if binary is not None and not binary.exists():
        raise SystemExit(f"Benchmark binary not found: {binary}")

    supported = (PINOCCHIO_PROBLEMS if args.library == "pinocchio"
                 else (GRID_PROBLEMS if args.library == "grid" else spec.PROBLEMS))

    with open(csv_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_FIELDS)
        for problem in args.problems:
            if problem not in supported:
                continue
            for model_name in args.models:
                if model_name not in spec.problem_models(problem):
                    continue
                floating = spec.floating_base(problem, model_name)
                info = spec.model_info(articulus, model_name, floating)
                sites = (spec.CONTACT_SITES[model_name] if problem == "sim_contacts"
                         else (spec.IK_SITES[model_name] if problem == "ik" else ()))
                contact_kind = spec.CONTACT_KIND.get(model_name, "")
                contact_dim = (len(sites) * (3 if contact_kind == "point" else 6)
                               if problem == "sim_contacts" else 0)
                over_budget = False
                for robots in args.robots:
                    if over_budget:
                        continue
                    inputs = spec.make_inputs(articulus, problem, model_name, robots, args.seed)
                    arrays = {
                        "kp": info.kp,
                        "kd": info.kd,
                        "inertia": info.inertia,
                    }
                    for field in ("q", "v", "tau", "a", "q_target", "scale",
                                  "target_p", "target_r", "q_goal"):
                        val = getattr(inputs, field)
                        if val is not None:
                            arrays[field] = val
                    with tempfile.TemporaryDirectory(prefix="cpp-prob-") as tmp:
                        tmp_path = Path(tmp)
                        inp_file = tmp_path / "inputs.bin"
                        out_file = tmp_path / "outputs.bin"
                        sites_file = tmp_path / "sites.txt"
                        write_arrays(inp_file, arrays)
                        if sites:
                            write_sites(sites_file, model_name, sites)
                        cmd = [
                            str(binary),
                            "--problem", problem,
                            "--urdf", str(spec.URDFS[model_name]),
                            "--floating", "1" if floating else "0",
                            "--robots", str(robots),
                            "--precision", args.precision,
                            "--inputs", str(inp_file),
                            "--samples", str(args.samples),
                            "--sample-ms", str(args.sample_ms),
                            "--warmup-ms", str(args.warmup_ms),
                            "--max-call-s", str(args.max_call_s),
                        ]
                        if args.device == "cpu":
                            cpp_backend = ("pinocchio" if args.library == "pinocchio"
                                           else ("simd" if args.scheme == "simd" else "cpu"))
                            cmd += ["--backend", cpp_backend, "--threads", str(args.threads)]
                        if sites:
                            cmd += ["--sites", str(sites_file)]
                        if contact_kind:
                            cmd += ["--contact-kind", contact_kind]
                        do_save = robots in save_set
                        if do_save:
                            cmd += ["--outputs", str(out_file)]
                        proc = subprocess.run(cmd, check=True, text=True, capture_output=True)
                        for line in proc.stdout.splitlines():
                            if not line.startswith("RESULT "):
                                continue
                            parts = dict(tok.split("=", 1) for tok in line.split()[1:])
                            mode = parts["mode"]
                            ms = float(parts["ms"])
                            ns_batch = ms * 1e6
                            ns_robot = ns_batch / robots
                            us_r = ms * 1e3 / robots
                            print(f"RESULT problem={problem} model={model_name} backend={backend} "
                                  f"precision={args.precision} robots={robots} mode={mode} "
                                  f"ms={ms:.4f} us_per_robot={us_r:.4f}", flush=True)
                            writer.writerow(["problems", model_name, "random", args.precision,
                                             problem, backend, robots, problem, mode,
                                             f"{ns_batch:.10g}", f"{ns_robot:.10g}", ""])
                            handle.flush()
                            if mode == "compute" and ms * 1e-3 > args.max_call_s:
                                over_budget = True
                                print(f"SKIP {backend} {problem} {model_name} robots>{robots}: "
                                      f"{ms * 1e-3:.1f} s per call", flush=True)
                        if do_save and out_file.exists():
                            raw = read_arrays(out_file)
                            shaped = reshape_outputs(problem, raw, robots, info, len(sites),
                                                     contact_dim)
                            npz = outputs_dir / f"{problem}-{model_name}-{args.precision}-{robots}-{backend}.npz"
                            np.savez(npz, **shaped)


if __name__ == "__main__":
    main()
