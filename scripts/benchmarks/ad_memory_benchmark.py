#!/usr/bin/env python3
"""Reproducible GPU memory (VRAM) and time benchmark for T-step BPTT:
Articulus PyTorch matrix-free VJP vs Articulus JAX matrix-free VJP vs dense Jacobian backward
vs frax (JAX auto-diff).

Examples:
    # Articulus Torch VJP vs Articulus JAX VJP vs Dense (and frax if installed):
    python scripts/benchmarks/ad_memory_benchmark.py --robots panda,go2,g1 --batches 128,1024 --horizon 50 --markdown

    # With frax/JAX in a separate virtualenv:
    python scripts/benchmarks/ad_memory_benchmark.py --frax-python /path/to/venv/bin/python --markdown
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import pathlib
import re
import subprocess
import sys
import time

import numpy as np

ASSET_DIR = pathlib.Path(__file__).resolve().parents[2] / "assets" / "urdf"
URDFS = {
    "panda": "panda/panda.urdf",
    "go2": "go2/go2.urdf",
    "g1": "g1/g1_23dof.urdf",
    "talos": "talos/talos.urdf",
}


# ---------------------------------------------------------------------------
# Isolated frax (JAX) worker — runs in a fresh subprocess per (robot, B) so
# XLA's memory pool never contends with PyTorch's caching allocator and
# device.memory_stats()["peak_bytes_in_use"] is uncontaminated per cell.
# ---------------------------------------------------------------------------

def _run_frax_worker(args) -> None:
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")
    os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "float32")
    try:
        import jax
        jax.config.update("jax_enable_x64", args.dtype == "float64")
        import jax.numpy as jnp
        import frax
    except Exception as exc:
        print(json.dumps({"error": f"import failed: {exc}"}))
        sys.exit(2)

    try:
        gpu = jax.devices("gpu")[0]
    except Exception as exc:
        print(json.dumps({"error": f"no JAX GPU device: {exc}"}))
        sys.exit(2)

    joints = [j for j in args.joints.split(",") if j]
    robot = frax.Robot(args.urdf, joint_ordering=joints, floating_base=None)
    nv = robot.nv
    B, T, dt = args.batch, args.horizon, args.dt
    jdtype = jnp.float64 if args.dtype == "float64" else jnp.float32

    def step_single(carry, tau_t):
        q, v = carry
        a = robot.forward_dynamics(q, v, tau_t, None)
        v_next = v + dt * a
        q_next = q + dt * v_next
        return (q_next, v_next), None

    def rollout_single(q0_i, v0_i, tau_i):
        (q_T, v_T), _ = jax.lax.scan(step_single, (q0_i, v0_i), tau_i)
        return jnp.sum(q_T * q_T) + jnp.sum(v_T * v_T)

    def batch_loss(q0, v0, tau_seq):
        # tau_seq: (B, T, nv)
        losses = jax.vmap(rollout_single)(q0, v0, tau_seq)
        return jnp.mean(losses)

    grad_fn = jax.jit(jax.grad(batch_loss, argnums=2))

    q0 = jax.device_put(jnp.zeros((B, nv), dtype=jdtype), gpu)
    v0 = jax.device_put(jnp.zeros((B, nv), dtype=jdtype), gpu)
    tau_seq = jax.device_put(jnp.zeros((B, T, nv), dtype=jdtype), gpu)

    try:
        # Warmup / compile
        g = grad_fn(q0, v0, tau_seq)
        jax.block_until_ready(g)

        times = []
        for _ in range(args.reps):
            t0 = time.perf_counter()
            g = grad_fn(q0, v0, tau_seq)
            jax.block_until_ready(g)
            times.append((time.perf_counter() - t0) * 1e3)

        stats = gpu.memory_stats() or {}
        peak_bytes = stats.get("peak_bytes_in_use", 0)
        peak_mb = peak_bytes / (1024 * 1024)
        print(json.dumps({"ms": float(np.median(times)), "mb": float(peak_mb), "oom": False}))
    except Exception as exc:
        msg = str(exc)
        is_oom = ("RESOURCE_EXHAUSTED" in msg) or ("Out of memory" in msg) or ("OOM" in msg)
        print(json.dumps({"oom": is_oom, "error": msg}))
        sys.exit(0 if is_oom else 1)


def _probe_frax(frax_python: str) -> tuple[bool, str]:
    cmd = [
        frax_python,
        "-c",
        "import jax, frax; jax.devices('gpu')[0]; print('ok')",
    ]
    env = dict(os.environ)
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=60)
    except Exception as exc:
        return False, str(exc)
    if proc.returncode == 0 and "ok" in proc.stdout:
        return True, ""
    err = (proc.stderr or proc.stdout).strip().splitlines()
    return False, err[-1] if err else f"exit code {proc.returncode}"


def bench_frax_subprocess(
    frax_python: str,
    urdf_path: str,
    joints: list[str],
    B: int,
    T: int,
    dt: float,
    dtype_str: str,
    reps: int,
) -> tuple[float, float]:
    cmd = [
        frax_python,
        str(pathlib.Path(__file__).resolve()),
        "--_frax-worker",
        "--urdf", urdf_path,
        "--joints", ",".join(joints),
        "--batch", str(B),
        "--horizon", str(T),
        "--dt", str(dt),
        "--dtype", dtype_str,
        "--reps", str(reps),
    ]
    env = dict(os.environ)
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")
    env.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "float32")
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        return float("nan"), float("nan")
    try:
        data = json.loads(lines[-1])
    except json.JSONDecodeError:
        return float("nan"), float("nan")
    if data.get("oom") or "ms" not in data:
        return float("nan"), float("nan")
    return float(data["ms"]), float(data["mb"])


# ---------------------------------------------------------------------------
# Isolated Articulus JAX worker — runs in a fresh subprocess per (robot, B) so
# XLA's memory pool never contends with PyTorch's caching allocator and
# device.memory_stats()["peak_bytes_in_use"] is uncontaminated per cell.
# ---------------------------------------------------------------------------

def _run_articulus_jax_worker(args) -> None:
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")
    os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "float32")
    os.environ.setdefault(
        "XLA_FLAGS",
        "--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUDNN,CUSTOM_CALL,CONDITIONAL",
    )
    try:
        import jax
        jax.config.update("jax_enable_x64", args.dtype == "float64")
        import jax.numpy as jnp
        import articulus as arti
        import articulus.jax as aj
    except Exception as exc:
        print(json.dumps({"error": f"import failed: {exc}"}))
        sys.exit(2)

    try:
        gpu = jax.devices("gpu")[0]
    except Exception as exc:
        print(json.dumps({"error": f"no JAX GPU device: {exc}"}))
        sys.exit(2)

    m = arti.load_urdf(args.urdf, allow_mimic_joints=True)
    model = m.to_float32() if args.dtype == "float32" else m
    nv = model.nv
    B, T, dt = args.batch, args.horizon, args.dt
    jdtype = jnp.float64 if args.dtype == "float64" else jnp.float32
    npdtype = np.float64 if args.dtype == "float64" else np.float32

    def step_fn(carry, tau_t):
        q, v = carry
        q_next, v_next = aj.step(model, q, v, tau_t, dt)
        return (q_next, v_next), None

    def batch_loss(q0, v0, tau_seq):
        (q_T, v_T), _ = jax.lax.scan(step_fn, (q0, v0), tau_seq)
        return (jnp.sum(q_T * q_T) + jnp.sum(v_T * v_T)) / B

    grad_fn = jax.jit(jax.grad(batch_loss, argnums=2))

    q0_np = np.repeat(np.asarray(arti.neutral(model), dtype=npdtype)[None], B, axis=0)
    q0 = jax.device_put(q0_np, gpu)
    v0 = jax.device_put(np.zeros((B, nv), dtype=npdtype), gpu)
    tau_seq = jax.device_put(np.zeros((T, B, nv), dtype=npdtype), gpu)

    try:
        g = grad_fn(q0, v0, tau_seq)
        jax.block_until_ready(g)

        times = []
        for _ in range(args.reps):
            t0 = time.perf_counter()
            g = grad_fn(q0, v0, tau_seq)
            jax.block_until_ready(g)
            times.append((time.perf_counter() - t0) * 1e3)

        stats = gpu.memory_stats() or {}
        peak_bytes = stats.get("peak_bytes_in_use", 0)
        peak_mb = peak_bytes / (1024 * 1024)
        print(json.dumps({"ms": float(np.median(times)), "mb": float(peak_mb), "oom": False}))
    except Exception as exc:
        msg = str(exc)
        is_oom = ("RESOURCE_EXHAUSTED" in msg) or ("Out of memory" in msg) or ("OOM" in msg)
        print(json.dumps({"oom": is_oom, "error": msg}))
        sys.exit(0 if is_oom else 1)


def _probe_articulus_jax(jax_python: str) -> tuple[bool, str]:
    cmd = [
        jax_python,
        "-c",
        "import jax, articulus.jax; jax.devices('gpu')[0]; print('ok')",
    ]
    env = dict(os.environ)
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=60)
    except Exception as exc:
        return False, str(exc)
    if proc.returncode == 0 and "ok" in proc.stdout:
        return True, ""
    err = (proc.stderr or proc.stdout).strip().splitlines()
    return False, err[-1] if err else f"exit code {proc.returncode}"


def bench_articulus_jax_subprocess(
    jax_python: str,
    urdf_path: str,
    B: int,
    T: int,
    dt: float,
    dtype_str: str,
    reps: int,
) -> tuple[float, float]:
    cmd = [
        jax_python,
        str(pathlib.Path(__file__).resolve()),
        "--_jax-worker",
        "--urdf", urdf_path,
        "--batch", str(B),
        "--horizon", str(T),
        "--dt", str(dt),
        "--dtype", dtype_str,
        "--reps", str(reps),
    ]
    env = dict(os.environ)
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")
    env.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "float32")
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        return float("nan"), float("nan")
    try:
        data = json.loads(lines[-1])
    except json.JSONDecodeError:
        return float("nan"), float("nan")
    if data.get("oom") or "ms" not in data:
        return float("nan"), float("nan")
    return float(data["ms"]), float(data["mb"])


# ---------------------------------------------------------------------------
# Articulus (PyTorch + CUDA) benchmarks
# ---------------------------------------------------------------------------

def load_model(arti, name: str, dtype_str: str):
    path = str(ASSET_DIR / URDFS[name])
    m = arti.load_urdf(path, allow_mimic_joints=True)
    return (m.to_float32() if dtype_str == "float32" else m), path


def bench_articulus_vjp(arti, at, torch, model, B: int, T: int, dt: float, dtype, reps: int):
    device = torch.device("cuda")
    ws = at.make_workspace(model, B, device=device)
    q0 = torch.tensor(
        np.repeat(np.asarray(arti.neutral(model))[None], B, axis=0), device=device, dtype=dtype
    )
    v0 = torch.zeros(B, model.nv, device=device, dtype=dtype)
    tau_seq = torch.zeros(T, B, model.nv, device=device, dtype=dtype, requires_grad=True)

    def run_once():
        if tau_seq.grad is not None:
            tau_seq.grad = None
        q, v = q0, v0
        for t in range(T):
            q, v = at.step(model, q, v, tau_seq[t], dt, workspace=ws)
        loss = (q.pow(2).sum() + v.pow(2).sum()) / B
        loss.backward()

    run_once()
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    base_alloc = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)

    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        run_once()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    peak_mb = max(0, torch.cuda.max_memory_allocated(device) - base_alloc) / (1024 * 1024)
    return float(np.median(times)), peak_mb


def bench_articulus_dense(arti, torch, model, B: int, T: int, dt: float, dtype, reps: int):
    """Equivalent T-step BPTT using dense per-step Jacobians from `step_derivatives_cuda`."""
    device = torch.device("cuda")
    dm = arti.cuda.DeviceModel32(model) if dtype == torch.float32 else arti.cuda.DeviceModel(model)
    batch = arti.cuda.Batch32(dm, model, B) if dtype == torch.float32 else arti.cuda.Batch(dm, model, B)
    nv = model.nv
    q0 = torch.tensor(
        np.repeat(np.asarray(arti.neutral(model))[None], B, axis=0), device=device, dtype=dtype
    )
    v0 = torch.zeros(B, nv, device=device, dtype=dtype)
    tau_seq = torch.zeros(T, B, nv, device=device, dtype=dtype)

    def run_once():
        q, v = q0, v0
        saved = []
        for t in range(T):
            batch.upload_cuda(q=q, v=v, tau=tau_seq[t])
            dq_dq, dq_dv, dq_dtau, dv_dq, dv_dv, dv_dtau, q, v = arti.cuda.step_derivatives_cuda(
                batch, dt
            )
            saved.append((dq_dq, dq_dv, dq_dtau, dv_dq, dv_dv, dv_dtau))
        q_bar = (2.0 / B) * q
        v_bar = (2.0 / B) * v
        tau_bars = []
        for dq_dq, dq_dv, dq_dtau, dv_dq, dv_dv, dv_dtau in reversed(saved):
            qb = q_bar.unsqueeze(1)
            vb = v_bar.unsqueeze(1)
            tb = (
                torch.bmm(qb, dq_dtau.view(B, nv, nv)) + torch.bmm(vb, dv_dtau.view(B, nv, nv))
            ).squeeze(1)
            next_q_bar = (
                torch.bmm(qb, dq_dq.view(B, nv, nv)) + torch.bmm(vb, dv_dq.view(B, nv, nv))
            ).squeeze(1)
            next_v_bar = (
                torch.bmm(qb, dq_dv.view(B, nv, nv)) + torch.bmm(vb, dv_dv.view(B, nv, nv))
            ).squeeze(1)
            tau_bars.append(tb)
            q_bar, v_bar = next_q_bar, next_v_bar
        return tau_bars

    run_once()
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    base_alloc = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)

    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        run_once()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    peak_mb = max(0, torch.cuda.max_memory_allocated(device) - base_alloc) / (1024 * 1024)
    return float(np.median(times)), peak_mb


def _fmt(val: float, spec: str = ".2f", na: str = "OOM") -> str:
    return format(val, spec) if np.isfinite(val) else na


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robots", default="panda,go2,g1,talos")
    parser.add_argument("--batches", default="128,1024,4096")
    parser.add_argument("--horizon", type=int, default=50)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument(
        "--backends",
        default="vjp,jax,dense,frax",
        help="comma-separated subset of: vjp, jax, dense, frax",
    )
    parser.add_argument(
        "--jax-python",
        default=None,
        help="Python interpreter with articulus.jax + jax installed (defaults to --frax-python or current Python)",
    )
    parser.add_argument(
        "--frax-python",
        default=sys.executable,
        help="Python interpreter with jax + frax installed (runs in an isolated subprocess per cell)",
    )
    parser.add_argument("--out", default="", help="optional CSV output path")
    parser.add_argument("--markdown", action="store_true", help="print Markdown table")
    parser.add_argument(
        "--doc",
        default="",
        help="rewrite <!-- bench:begin ad_memory --> ... <!-- bench:end ad_memory --> in this Markdown file",
    )
    # Internal worker arguments for isolated JAX / frax subprocesses
    parser.add_argument("--_frax-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_jax-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--urdf", default="", help=argparse.SUPPRESS)
    parser.add_argument("--joints", default="", help=argparse.SUPPRESS)
    parser.add_argument("--batch", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._frax_worker:
        _run_frax_worker(args)
        return
    if args._jax_worker:
        _run_articulus_jax_worker(args)
        return

    import torch
    import articulus as arti
    import articulus.torch as at

    if not torch.cuda.is_available() or arti.cuda is None:
        sys.exit("CUDA GPU and articulus.cuda are required for ad_memory_benchmark.py")

    requested = {b.strip().lower() for b in args.backends.split(",") if b.strip()}
    use_jax = "jax" in requested
    use_dense = "dense" in requested
    use_frax = "frax" in requested
    jax_python = args.jax_python or args.frax_python or sys.executable
    if use_jax:
        ok, reason = _probe_articulus_jax(jax_python)
        if not ok:
            print(
                f"Note: articulus.jax GPU not available via {jax_python} ({reason}); "
                f"skipping Articulus JAX column (pass --jax-python PATH to include it)."
            )
            use_jax = False
    if use_frax:
        ok, reason = _probe_frax(args.frax_python)
        if not ok:
            print(
                f"Note: frax/JAX GPU not available via {args.frax_python} ({reason}); "
                f"skipping frax column (pass --frax-python PATH to include it)."
            )
            use_frax = False

    tdtype = torch.float32 if args.dtype == "float32" else torch.float64
    robots = [r.strip() for r in args.robots.split(",") if r.strip()]
    batches = [int(b.strip()) for b in args.batches.split(",") if b.strip()]

    rows = []
    print(f"GPU: {torch.cuda.get_device_name(0)}, horizon T={args.horizon}, dtype={args.dtype}")
    for rname in robots:
        model, urdf_path = load_model(arti, rname, args.dtype)
        joints = [model.joint_name(body) for body in range(1, model.num_bodies)]
        for B in batches:
            vjp_ms, vjp_mb = bench_articulus_vjp(
                arti, at, torch, model, B, args.horizon, args.dt, tdtype, args.reps
            )

            jax_ms = jax_mb = float("nan")
            if use_jax:
                gc.collect()
                torch.cuda.empty_cache()
                jax_ms, jax_mb = bench_articulus_jax_subprocess(
                    jax_python, urdf_path, B, args.horizon, args.dt, args.dtype, args.reps
                )

            dense_ms = dense_mb = float("nan")
            if use_dense:
                try:
                    dense_ms, dense_mb = bench_articulus_dense(
                        arti, torch, model, B, args.horizon, args.dt, tdtype, args.reps
                    )
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()

            frax_ms = frax_mb = float("nan")
            if use_frax:
                # Release PyTorch's cached blocks before spawning the JAX subprocess
                gc.collect()
                torch.cuda.empty_cache()
                frax_ms, frax_mb = bench_frax_subprocess(
                    args.frax_python, urdf_path, joints, B, args.horizon, args.dt, args.dtype, args.reps
                )

            row = {
                "robot": rname,
                "nv": model.nv,
                "batch": B,
                "horizon": args.horizon,
                "dtype": args.dtype,
                "vjp_ms": vjp_ms,
                "vjp_mb": vjp_mb,
            }
            parts = [f"{rname:6s} (nv={model.nv:2d}) B={B:4d}: Torch VJP {vjp_ms:6.2f} ms / {vjp_mb:6.1f} MB"]
            if use_jax:
                row["jax_ms"] = jax_ms
                row["jax_mb"] = jax_mb
                parts.append(
                    f"JAX VJP {_fmt(jax_ms, '6.2f')} ms / {_fmt(jax_mb, '6.1f')} MB"
                )
            if use_dense:
                row["dense_ms"] = dense_ms
                row["dense_mb"] = dense_mb
                row["dense_vjp_speedup"] = dense_ms / vjp_ms if np.isfinite(dense_ms) else float("nan")
                row["dense_vjp_mem_ratio"] = dense_mb / vjp_mb if np.isfinite(dense_mb) else float("nan")
                parts.append(
                    f"Dense {_fmt(dense_ms, '6.2f')} ms / {_fmt(dense_mb, '6.1f')} MB "
                    f"({_fmt(row['dense_vjp_mem_ratio'], '.2f', '—')}x VRAM)"
                )
            if use_frax:
                row["frax_ms"] = frax_ms
                row["frax_mb"] = frax_mb
                row["frax_vjp_speedup"] = frax_ms / vjp_ms if np.isfinite(frax_ms) else float("nan")
                row["frax_vjp_mem_ratio"] = frax_mb / vjp_mb if np.isfinite(frax_mb) else float("nan")
                parts.append(
                    f"frax {_fmt(frax_ms, '6.2f')} ms / {_fmt(frax_mb, '6.1f')} MB "
                    f"({_fmt(row['frax_vjp_mem_ratio'], '.2f', '—')}x VRAM)"
                )
            rows.append(row)
            print(" | ".join(parts))

    if args.out:
        with open(args.out, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {args.out}")

    if args.markdown or args.doc:
        headers = ["Robot ($n_v$)", "Batch", "Torch VJP (ms)", "Torch VJP VRAM (MB)"]
        aligns = ["---", "---:", "---:", "---:"]
        if use_jax:
            headers += ["JAX VJP (ms)", "JAX VJP VRAM (MB)"]
            aligns += ["---:", "---:"]
        if use_dense:
            headers += ["Dense (ms)", "Dense VRAM (MB)", "Dense / VJP VRAM"]
            aligns += ["---:", "---:", "---:"]
        if use_frax:
            headers += ["frax JAX (ms)", "frax VRAM (MB)", "frax / VJP VRAM"]
            aligns += ["---:", "---:", "---:"]
        md_lines = [
            "| " + " | ".join(headers) + " |",
            "|" + "|".join(aligns) + "|",
        ]
        for r in rows:
            cells = [
                f"{r['robot']} ({r['nv']})",
                str(r["batch"]),
                f"**{r['vjp_ms']:.2f}**",
                f"**{r['vjp_mb']:,.1f}**",
            ]
            if use_jax:
                cells += [
                    _fmt(r["jax_ms"], ".2f"),
                    _fmt(r["jax_mb"], ",.1f"),
                ]
            if use_dense:
                cells += [
                    _fmt(r["dense_ms"], ".2f"),
                    _fmt(r["dense_mb"], ",.1f"),
                    _fmt(r["dense_vjp_mem_ratio"], ".2f", "—")
                    + ("×" if np.isfinite(r["dense_vjp_mem_ratio"]) else ""),
                ]
            if use_frax:
                cells += [
                    _fmt(r["frax_ms"], ".2f"),
                    _fmt(r["frax_mb"], ",.1f"),
                    _fmt(r["frax_vjp_mem_ratio"], ".2f", "—")
                    + ("×" if np.isfinite(r["frax_vjp_mem_ratio"]) else ""),
                ]
            md_lines.append("| " + " | ".join(cells) + " |")
        md_block = "\n".join(md_lines)
        if args.markdown:
            print("\n" + md_block)
        if args.doc:
            doc_path = pathlib.Path(args.doc)
            text = doc_path.read_text(encoding="utf-8")
            pattern = re.compile(
                r"(<!-- bench:begin ad_memory -->\n).*?(<!-- bench:end ad_memory -->)", re.S
            )
            if not pattern.search(text):
                sys.exit(f"Marker <!-- bench:begin ad_memory --> not found in {doc_path}")
            updated = pattern.sub(rf"\g<1>{md_block}\n\g<2>", text, count=1)
            doc_path.write_text(updated, encoding="utf-8")
            print(f"Updated {doc_path} (block: ad_memory)")


if __name__ == "__main__":
    main()
