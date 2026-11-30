#!/usr/bin/env python3
"""Run GRiD's pure C++/CUDA whole-problem benchmark (benchmarks/problems/grid_problems.cu).

Uses `grid_rbd.register_robot` only to generate/locate each variant's cached `grid.cuh`, compiles
`grid_problems.cu` once per (model, floating, mode, precision) into a cached binary, runs it with
zero Python or PyTorch overhead during timing (CUDA graphs + cudaEventRecord for `compute`, pinned
H2D/D2H + steady_clock for `end-to-end`), saves `.npz` outputs compatible with
`problem_benchmark.py --check`, and writes the exact `problem_benchmark.py` CSV schema.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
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
from problems.torch_impl import (  # noqa: E402
    GRID_ALGORITHMS,
    GRID_IK_ALGORITHMS,
    _grid_environment,
    grid_ik_targets,
    grid_joint_names,
)

CSV_FIELDS = ("family", "model", "pose", "precision", "scenario", "backend", "robots",
              "algorithm", "mode", "ns_per_batch", "ns_per_robot", "checksum")
GRID_PROBLEMS = ("sim", "trajopt_fd", "trajopt_id", "bptt", "ik")
SOURCE = ROOT / "benchmarks" / "problems" / "grid_problems.cu"
PROBLEM_IO_DIR = ROOT / "benchmarks" / "problems"
CACHE_ROOT = Path.home() / ".cache" / "articulus-grid-bench"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--precision", choices=("float", "double"), required=True)
    p.add_argument("--problems", nargs="+", default=list(GRID_PROBLEMS),
                   choices=list(GRID_PROBLEMS))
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


def find_nvcc() -> str:
    for candidate in (shutil.which("nvcc"), "/opt/cuda/bin/nvcc", "/usr/local/cuda/bin/nvcc"):
        if candidate and Path(candidate).exists():
            return candidate
    raise RuntimeError("nvcc not found on PATH or in /opt/cuda/bin")


def find_glass_dir() -> Path:
    import grid_rbd
    grid_root = Path(grid_rbd.__file__).resolve().parents[2]
    glass = grid_root / "external" / "GLASS"
    if not glass.exists():
        raise RuntimeError(f"GRiD GLASS include directory not found at {glass}")
    return glass


def ensure_binary(grid_dir: Path, precision: str, model_name: str, floating: bool,
                  ik: bool) -> Path:
    h = hashlib.sha256()
    h.update(SOURCE.read_bytes())
    h.update((PROBLEM_IO_DIR / "problem_io.hpp").read_bytes())
    src_hash = h.hexdigest()[:12]
    mode = "ik" if ik else "dyn"
    base = "fl" if floating else "fx"
    key = f"prob-{model_name}-{base}-{mode}-{precision}-{grid_dir.name[:12]}-{src_hash}"
    out_dir = CACHE_ROOT / key
    binary = out_dir / "grid_problems"
    if binary.exists():
        return binary
    out_dir.mkdir(parents=True, exist_ok=True)
    nvcc = find_nvcc()
    glass = find_glass_dir()
    cmd = [
        nvcc, "-std=c++20", "-O3", "-ftz=true", "-prec-div=false", "-prec-sqrt=false",
        "--expt-relaxed-constexpr", "-arch=native", "-DGRID_GPUERRCHK_NO_EXIT",
        f"-I{grid_dir}", f"-I{glass}", f"-I{glass / 'src'}", f"-I{PROBLEM_IO_DIR}",
    ]
    if precision == "double":
        cmd.append("-DGRID_BENCH_DOUBLE")
    if ik:
        cmd.append("-DGRID_PROB_MODE_IK")
    else:
        cmd.append("-DGRID_PROB_MODE_DYNAMICS")
    tmp_bin = out_dir / f"grid_problems.{os.getpid()}"
    cmd += [str(SOURCE), "-o", str(tmp_bin)]
    print(f"COMPILE GRiD C++ problems {model_name} ({base}/{mode}) {precision} -> {binary}",
          flush=True)
    subprocess.run(cmd, check=True)
    tmp_bin.replace(binary)
    return binary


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


def register_grid_handle(model_name: str, floating: bool, precision: str, ik: bool):
    import grid_rbd
    _grid_environment()
    dtype = "float32" if precision == "float" else "float64"
    base = "floating" if floating else "fixed"
    # Use numpy backend so we don't even build a PyTorch extension wrapper if uncached.
    common = dict(backend="numpy", floating_base=floating, dtype=dtype,
                  max_batch_size=max(spec.ROBOTS), enable_mujoco_kernels=False)
    if ik:
        targets, placements = grid_ik_targets(model_name)
        if len(targets) == 1:
            common["ee_joint_names"] = targets
        handle = grid_rbd.register_robot(f"problems-{model_name}-{base}-ik-{dtype}",
                                         str(spec.URDFS[model_name]),
                                         algorithm_list=GRID_IK_ALGORITHMS, **common)
        return handle, targets, placements
    handle = grid_rbd.register_robot(f"problems-{model_name}-{base}-{dtype}",
                                     str(spec.URDFS[model_name]),
                                     algorithm_list=GRID_ALGORITHMS, **common)
    return handle, None, None


def perm_helpers(info: spec.ModelInfo, handle, floating: bool):
    """Build forward and inverse permutations for joints (nj) and full tangent (nv)."""
    j_perm = spec.joint_order(info, grid_joint_names(handle))
    j_inv = np.argsort(j_perm)
    if floating:
        v_perm = np.concatenate([np.array([3, 4, 5, 0, 1, 2], dtype=int), j_perm + 6])
    else:
        v_perm = j_perm
    v_inv = np.argsort(v_perm)
    return j_perm, j_inv, v_perm, v_inv


def q_to_grid(q: np.ndarray, j_perm: np.ndarray, floating: bool) -> np.ndarray:
    qg = spec.q_to_grid(q, floating)
    if floating:
        return np.concatenate([qg[..., :7], qg[..., 7:][..., j_perm]], axis=-1)
    return qg[..., j_perm]


def q_from_grid(qg: np.ndarray, j_inv: np.ndarray, floating: bool) -> np.ndarray:
    if floating:
        qc = np.concatenate([qg[..., :7], qg[..., 7:][..., j_inv]], axis=-1)
    else:
        qc = qg[..., j_inv]
    return spec.q_from_grid(qc, floating)


def decode_outputs(problem: str, raw: dict[str, np.ndarray], robots: int, info: spec.ModelInfo,
                   floating: bool, j_inv: np.ndarray, v_inv: np.ndarray,
                   n_sites: int) -> dict[str, np.ndarray]:
    nq, nv = info.nq, info.nv
    nj = nv - info.jv
    if problem == "sim":
        q = q_from_grid(raw["q"].reshape(robots, nq), j_inv, floating)
        v = raw["v"].reshape(robots, nv)[:, v_inv]
        return {"q": q, "v": v}
    if problem in ("trajopt_fd", "trajopt_id"):
        x = raw["x_pitched"].reshape(robots, nq)[:, :nv][:, v_inv]
        halves = raw["grad"].reshape(robots, 2, nv, nv).swapaxes(-1, -2)
        dq = halves[:, 0][:, v_inv][:, :, v_inv]
        dv = halves[:, 1][:, v_inv][:, :, v_inv]
        dx = raw["dx_raw"].reshape(robots, nv, nv)
        if problem == "trajopt_fd":
            eye = np.eye(nv, dtype=np.float64)[None, :, :]
            dx = dx + np.swapaxes(dx, -1, -2) - dx * eye
        dx = dx[:, v_inv][:, :, v_inv]
        return {"x": x, "dq": dq, "dv": dv, "dx": dx}
    if problem == "bptt":
        u_srj = raw["u_srj"].reshape(spec.BPTT_STEPS, robots, nj)
        u_rsj = np.swapaxes(u_srj, 0, 1)[:, :, j_inv]
        return {"loss": raw["loss"].reshape(spec.BPTT_ITERATIONS), "u": u_rsj}
    if problem == "ik":
        q = q_from_grid(raw["q"].reshape(robots, nq), j_inv, floating)
        return {
            "q": q,
            "grad_p": raw["grad_p"].reshape(robots, n_sites, 3),
            "grad_theta": raw["grad_theta"].reshape(robots, n_sites, 3),
        }
    raise ValueError(problem)


def main() -> None:
    args = parse_args()
    py_dir = Path(args.build_dir) / "python"
    if py_dir.is_dir() and str(py_dir) not in sys.path:
        sys.path.insert(0, str(py_dir))
    articulus = import_articulus()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir = out_dir / "outputs"
    if args.save_robots:
        outputs_dir.mkdir(parents=True, exist_ok=True)

    backend = f"GRiD-C++-CUDA-{'f32' if args.precision == 'float' else 'f64'}"
    suffix = f"-{args.tag}" if args.tag else ""
    csv_path = out_dir / f"{backend}{suffix}.csv"
    save_set = set(args.save_robots)

    # Cache compiled binaries and handles per (model, floating, ik)
    cache: dict[tuple[str, bool, bool], tuple] = {}

    with open(csv_path, "w", newline="") as handle_csv:
        writer = csv.writer(handle_csv)
        writer.writerow(CSV_FIELDS)

        for problem in args.problems:
            ik = (problem == "ik")
            for model_name in args.models:
                floating = spec.floating_base(problem, model_name)
                key = (model_name, floating, ik)
                if key not in cache:
                    try:
                        gh, targets, placements = register_grid_handle(
                            model_name, floating, args.precision, ik)
                    except NotImplementedError as exc:
                        print(f"SKIP {backend} {problem} {model_name}: {exc}", flush=True)
                        cache[key] = None
                        continue
                    grid_dir = Path(gh._so_path).parent
                    binary = ensure_binary(grid_dir, args.precision, model_name, floating, ik)
                    cache[key] = (gh, targets, placements, binary)
                if cache[key] is None:
                    continue
                gh, targets, placements, binary = cache[key]
                info = spec.model_info(articulus, model_name, floating)
                j_perm, j_inv, v_perm, v_inv = perm_helpers(info, gh, floating)
                n_sites = len(spec.IK_SITES[model_name]) if ik else 0

                over_budget = False
                for robots in args.robots:
                    if over_budget:
                        continue
                    inputs = spec.make_inputs(articulus, problem, model_name, robots, args.seed)
                    arrays: dict[str, np.ndarray] = {
                        "q": q_to_grid(inputs.q, j_perm, floating),
                    }
                    if problem == "sim":
                        arrays["v"] = inputs.v[:, v_perm]
                        arrays["q_target"] = inputs.q_target[:, j_perm]
                        arrays["kp"] = info.kp[j_perm]
                        arrays["kd"] = info.kd[j_perm]
                    elif problem == "trajopt_fd":
                        arrays["v"] = inputs.v[:, v_perm]
                        arrays["tau"] = inputs.tau[:, v_perm]
                    elif problem == "trajopt_id":
                        arrays["v"] = inputs.v[:, v_perm]
                        arrays["a"] = inputs.a[:, v_perm]
                    elif problem == "bptt":
                        arrays["v"] = inputs.v[:, v_perm]
                        arrays["q_target"] = inputs.q_target[:, j_perm]
                        arrays["inertia"] = info.inertia[j_perm]
                    elif problem == "ik":
                        arrays["target_p"] = inputs.target_p
                        arrays["target_r"] = inputs.target_r
                        arrays["goal"] = inputs.q_goal[:, info.jq:][:, j_perm]
                        if placements is not None:
                            meta = gh._meta
                            leaves = [meta["joint_names"][j] for j in meta["leaf_jids"]]
                            leaf_idx = np.array([leaves.index(t) for t in targets],
                                                dtype=np.float64)
                            arrays["leaf_idx"] = leaf_idx
                            arrays["placements"] = placements.reshape(-1)
                        else:
                            arrays["leaf_idx"] = np.array([0.0], dtype=np.float64)
                            arrays["placements"] = np.zeros(0, dtype=np.float64)

                    with tempfile.TemporaryDirectory(prefix="grid-prob-") as tmp:
                        tmp_path = Path(tmp)
                        inp_file = tmp_path / "inputs.bin"
                        out_file = tmp_path / "outputs.bin"
                        write_arrays(inp_file, arrays)
                        cmd = [
                            str(binary),
                            "--problem", problem,
                            "--robots", str(robots),
                            "--inputs", str(inp_file),
                            "--samples", str(args.samples),
                            "--sample-ms", str(args.sample_ms),
                            "--warmup-ms", str(args.warmup_ms),
                            "--max-call-s", str(args.max_call_s),
                        ]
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
                            handle_csv.flush()
                            if mode == "compute" and ms * 1e-3 > args.max_call_s:
                                over_budget = True
                                print(f"SKIP {backend} {problem} {model_name} robots>{robots}: "
                                      f"{ms * 1e-3:.1f} s per call", flush=True)
                        if do_save and out_file.exists():
                            raw = read_arrays(out_file)
                            shaped = decode_outputs(problem, raw, robots, info, floating,
                                                    j_inv, v_inv, n_sites)
                            npz = (outputs_dir /
                                   f"{problem}-{model_name}-{args.precision}-{robots}-{backend}.npz")
                            np.savez(npz, **shaped)


if __name__ == "__main__":
    main()
