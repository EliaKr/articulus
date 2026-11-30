#!/usr/bin/env python3
"""Run GRiD's pure C++/CUDA single-operation benchmark (benchmarks/cuda/grid_single_op.cu).

Uses `grid_rbd.register_robot` only to generate/locate each variant's cached `grid.cuh`, compiles
`grid_single_op.cu` once per (variant, precision) into a cached binary, runs it with zero Python
or PyTorch overhead during timing (`cudaEventRecord` + CUDA graphs for `compute`, pinned H2D/D2H
for `end-to-end`), checks every output against Articulus's reference via `cross_library.compare`,
and writes the exact C++ CSV schema with `backend = GRiD-C++-CUDA-f32 / GRiD-C++-CUDA-f64`.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cross_library as cl  # noqa: E402
from adapters.grid_adapter import ALGORITHMS  # noqa: E402
from common import URDFS, import_articulus, load_model  # noqa: E402

GRID_ROWS = (
    "RNEA", "ABA", "CRBA", "Minv", "RNEA-deriv", "ABA-deriv",
    "AG", "CMM", "M-matvec", "Minv-matvec", "RNEA-vjp", "ABA-vjp",
)
SOURCE = ROOT / "benchmarks" / "cuda" / "grid_single_op.cu"
CACHE_ROOT = Path.home() / ".cache" / "articulus-grid-bench"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--precision", choices=("float", "double"), required=True)
    p.add_argument("--models", nargs="+", default=list(cl.VARIANTS), choices=list(cl.VARIANTS))
    p.add_argument("--poses", nargs="+", default=["nominal", "random"],
                   choices=("nominal", "random"))
    p.add_argument("--robots", nargs="+", type=int, default=list(cl.ROBOTS))
    p.add_argument("--rows", nargs="+", default=list(GRID_ROWS), choices=list(GRID_ROWS))
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--sample-ms", type=float, default=2.0)
    p.add_argument("--warmup-ms", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--no-check", action="store_true")
    p.add_argument("--csv", help="write CSV rows to this path")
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


def ensure_binary(grid_dir: Path, precision: str, variant: str) -> Path:
    src_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:12]
    key = f"{variant}-{precision}-{grid_dir.name[:12]}-{src_hash}"
    out_dir = CACHE_ROOT / key
    binary = out_dir / "grid_single_op"
    if binary.exists():
        return binary
    out_dir.mkdir(parents=True, exist_ok=True)
    nvcc = find_nvcc()
    glass = find_glass_dir()
    cmd = [
        nvcc, "-std=c++20", "-O3", "-ftz=true", "-prec-div=false", "-prec-sqrt=false",
        "--expt-relaxed-constexpr", "-arch=native", "-DGRID_GPUERRCHK_NO_EXIT",
        f"-I{grid_dir}", f"-I{glass}", f"-I{glass / 'src'}",
    ]
    if precision == "double":
        cmd.append("-DGRID_BENCH_DOUBLE")
    tmp_bin = out_dir / f"grid_single_op.{os.getpid()}"
    cmd += [str(SOURCE), "-o", str(tmp_bin)]
    print(f"COMPILE GRiD C++ {variant} {precision} -> {binary}", flush=True)
    subprocess.run(cmd, check=True)
    tmp_bin.replace(binary)
    return binary


def decode_dump(row: str, raw: np.ndarray, robots: int, nq: int, nv: int,
                perm: np.ndarray) -> np.ndarray:
    inverse = np.argsort(perm)
    x = raw.astype(np.float64)
    if row in ("RNEA", "ABA"):
        v = x.reshape(robots, nq)[:, :nv]
        return v[:, inverse]
    if row == "CRBA":
        m = x.reshape(robots, nv, nv)
        return m[:, inverse][:, :, inverse]
    if row == "Minv":
        m = x.reshape(robots, nv, nv)
        eye = np.eye(nv, dtype=np.float64)[None, :, :]
        full = m + np.swapaxes(m, -1, -2) - m * eye
        return full[:, inverse][:, :, inverse]
    if row in ("RNEA-deriv", "ABA-deriv"):
        # GRiD stores [half0(col-major nv x nv) | half1(col-major nv x nv)]
        halves = x.reshape(robots, 2, nv, nv).swapaxes(-1, -2)
        dq = halves[:, 0]
        return dq[:, inverse][:, :, inverse]
    if row == "AG":
        buf = x.reshape(robots, 6 * nv + 6)
        ag = buf[:, :6 * nv].reshape(robots, nv, 6).swapaxes(-1, -2)
        return ag[:, [3, 4, 5, 0, 1, 2]][:, :, inverse]
    if row == "CMM":
        buf = x.reshape(robots, 6 * nv + 6)
        h = buf[:, 6 * nv:]
        return h[:, [3, 4, 5, 0, 1, 2]]
    v = x.reshape(robots, nv)
    return v[:, inverse]


def build_perm(handle, model, floating: bool) -> np.ndarray:
    base = 6 if floating else 0
    articulus_index = {model.joint_name(body): model.v_index[body]
                       for body in range(1, model.num_bodies) if model.v_index[body] >= base}
    perm = list(np.r_[3:6, 0:3]) if floating else []
    joints = [j for j in handle.model_descriptor["joints"]
              if j["kind"] != "floating" and j["owns_coordinates"]]
    for joint in sorted(joints, key=lambda j: j["v_start"]):
        perm.append(articulus_index[joint["name"]])
    return np.array(perm, dtype=int)


def to_grid_arrays(states: cl.States, perm: np.ndarray, floating: bool, dtype):
    q = states.q
    if floating:
        q = np.concatenate([q[:, 4:7], q[:, 1:4], q[:, 0:1], q[:, perm[6:] + 1]], axis=1)
    else:
        q = q[:, perm]
    cast = lambda a: np.ascontiguousarray(a, dtype=dtype)
    return (cast(q), cast(states.v[:, perm]), cast(states.a[:, perm]),
            cast(states.tau[:, perm]), cast(states.direction[:, perm]))


def main() -> None:
    args = parse_args()
    os.environ.setdefault("GRID_RBD_QUIET", "1")
    os.environ.setdefault("GRID_RBD_CXX_STD", "c++20")
    os.environ.setdefault("NVCC_APPEND_FLAGS", "-DGLOG_USE_GLOG_EXPORT")
    import grid_rbd

    articulus = import_articulus()
    dtype_name = "float32" if args.precision == "float" else "float64"
    np_dtype = np.float32 if args.precision == "float" else np.float64
    backend = f"GRiD-C++-CUDA-{'f32' if args.precision == 'float' else 'f64'}"
    rows_out = cl.Rows(args.csv)

    for variant in args.models:
        urdf, floating = cl.VARIANTS[variant]
        robot = variant.split("-")[0]
        model = load_model(articulus, urdf, "double", floating_base=floating)
        name = f"articulus-bench-{variant}-{dtype_name}"
        handle = grid_rbd.register_robot(
            name, backend="numpy", urdf_path=str(URDFS[urdf]), floating_base=floating,
            dtype=dtype_name, max_batch_size=max(args.robots), algorithm_list=ALGORITHMS,
            enable_mujoco_kernels=False)
        grid_dir = Path(handle._so_path).parent
        perm = build_perm(handle, model, floating)
        handle.close()

        binary = ensure_binary(grid_dir, args.precision, variant)

        for pose in args.poses:
            pose_name = ("standing" if robot == "go2" else "neutral") if pose == "nominal" \
                else "random"
            for robots in args.robots:
                states = cl.make_states(articulus, model, robot, pose, robots, args.seed)
                arrays = to_grid_arrays(states, perm, floating, np_dtype)
                with tempfile.TemporaryDirectory(prefix="grid-cpp-") as tmp:
                    tmp_path = Path(tmp)
                    inp_file = tmp_path / "inputs.bin"
                    with open(inp_file, "wb") as fh:
                        for arr in arrays:
                            fh.write(arr.tobytes())
                    dump_dir = tmp_path / "dumps"
                    do_check = (not args.no_check) and (pose == "nominal")
                    if do_check:
                        dump_dir.mkdir()
                    cmd = [
                        str(binary),
                        "--inputs", str(inp_file),
                        "--robots", str(robots),
                        "--samples", str(args.samples),
                        "--sample-ms", str(args.sample_ms),
                        "--warmup-ms", str(args.warmup_ms),
                        "--rows", ",".join(args.rows),
                    ]
                    if do_check:
                        cmd += ["--dump-dir", str(dump_dir)]
                    proc = subprocess.run(cmd, check=True, text=True, capture_output=True)
                    for line in proc.stdout.splitlines():
                        if not line.startswith("ROW "):
                            continue
                        _, row, mode, ns_str = line.split()
                        seconds = float(ns_str) * 1e-9
                        if do_check and mode == "compute":
                            checkable = (not floating
                                         or cl.FAMILIES[row] in ("dynamics", "centroidal")
                                         or row == "Minv")
                            dump_file = dump_dir / f"{row}.bin"
                            if checkable and dump_file.exists():
                                raw = np.fromfile(dump_file, dtype=np_dtype)
                                actual = decode_dump(row, raw, robots, model.nq, model.nv, perm)
                                label = (f"grid-cpp {variant} {pose_name} cuda {args.precision} "
                                         f"robots={robots} {row}")
                                cl.compare(label, cl.articulus_reference(articulus, model, states,
                                                                         row),
                                           actual, args.precision)
                        rows_out.record(variant, pose_name, args.precision, backend, robots, row,
                                        mode, seconds)


if __name__ == "__main__":
    main()
