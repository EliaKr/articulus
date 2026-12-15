#!/usr/bin/env python3
"""Reproducible benchmark comparing forward-mode JVP (`tangent_group(k)` in PyTorch; `jax.jvp` /
`jax.vmap(jax.jvp)` in JAX, zero autograd tape) against reverse-mode VJP (BPTT) for wall-clock
time and peak GPU VRAM across horizons and k.

Example:
    python scripts/benchmarks/jvp_vs_vjp_benchmark.py --robot g1 --batch 1024 --horizons 20,50,100 --tangents 1,3,8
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


def _run_jax_worker(args) -> None:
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

    path = str(ASSET_DIR / URDFS[args.robot])
    m = arti.load_urdf(path, allow_mimic_joints=True)
    model = m.to_float32() if args.dtype == "float32" else m
    nv = model.nv
    B, T, k, dt = args.batch, args.jax_horizon, args.jax_k, args.dt
    npdtype = np.float64 if args.dtype == "float64" else np.float32

    q0_np = np.repeat(np.asarray(arti.neutral(model), dtype=npdtype)[None], B, axis=0)
    q0 = jax.device_put(q0_np, gpu)
    v0 = jax.device_put(np.zeros((B, nv), dtype=npdtype), gpu)
    tau = jax.device_put(np.zeros((B, nv), dtype=npdtype), gpu)

    def rollout_with_tau(q_in, v_in, tau_in):
        def _step(carry, _):
            q_c, v_c = carry
            return aj.step(model, q_c, v_c, tau_in, dt), None
        (q_T, v_T), _ = jax.lax.scan(_step, (q_in, v_in), None, length=T)
        return q_T, v_T

    if args.jax_mode == "vjp":
        def loss_fn(q_in, v_in, tau_in):
            q_T, v_T = rollout_with_tau(q_in, v_in, tau_in)
            return (jnp.sum(q_T * q_T) + jnp.sum(v_T * v_T)) / B
        fn = jax.jit(jax.grad(loss_fn, argnums=2))
        call = lambda: fn(q0, v0, tau)
    else:
        rng = np.random.default_rng(1)
        if k == 1:
            dq0 = jax.device_put((rng.standard_normal((B, nv)) * 0.01).astype(npdtype), gpu)
            dv0 = jax.device_put(np.zeros((B, nv), dtype=npdtype), gpu)
            dtau = jax.device_put((rng.standard_normal((B, nv)) * 0.01).astype(npdtype), gpu)
            fn = jax.jit(
                lambda q_, v_, t_, dq_, dv_, dt_: jax.jvp(
                    rollout_with_tau, (q_, v_, t_), (dq_, dv_, dt_)
                )[1][0]
            )
            call = lambda: fn(q0, v0, tau, dq0, dv0, dtau)
        else:
            dq0 = jax.device_put((rng.standard_normal((k, B, nv)) * 0.01).astype(npdtype), gpu)
            dv0 = jax.device_put(np.zeros((k, B, nv), dtype=npdtype), gpu)
            dtau = jax.device_put((rng.standard_normal((k, B, nv)) * 0.01).astype(npdtype), gpu)
            fn = jax.jit(
                lambda q_, v_, t_, dq_, dv_, dt_: jax.vmap(
                    lambda dqi, dvi, dti: jax.jvp(
                        rollout_with_tau, (q_, v_, t_), (dqi, dvi, dti)
                    )[1][0],
                    in_axes=(0, 0, 0),
                )(dq_, dv_, dt_)
            )
            call = lambda: fn(q0, v0, tau, dq0, dv0, dtau)

    try:
        out = call()
        jax.block_until_ready(out)
        times = []
        for _ in range(args.reps):
            t0 = time.perf_counter()
            out = call()
            jax.block_until_ready(out)
            times.append((time.perf_counter() - t0) * 1e3)
        stats = gpu.memory_stats() or {}
        peak_mb = stats.get("peak_bytes_in_use", 0) / (1024 * 1024)
        print(json.dumps({"ms": float(np.median(times)), "mb": float(peak_mb)}))
    except Exception as exc:
        print(json.dumps({"error": str(exc)}))
        sys.exit(1)


def _probe_jax(jax_python: str) -> tuple[bool, str]:
    cmd = [jax_python, "-c", "import jax, articulus.jax; jax.devices('gpu')[0]; print('ok')"]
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


def bench_jax_subprocess(
    jax_python: str, robot: str, B: int, T: int, k: int, dt: float,
    dtype_str: str, reps: int, mode: str,
) -> tuple[float, float]:
    cmd = [
        jax_python, str(pathlib.Path(__file__).resolve()),
        "--_jax-worker",
        "--robot", robot, "--batch", str(B), "--dt", str(dt),
        "--dtype", dtype_str, "--reps", str(reps),
        "--jax-mode", mode, "--jax-horizon", str(T), "--jax-k", str(k),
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
    if "ms" not in data:
        return float("nan"), float("nan")
    return float(data["ms"]), float(data["mb"])


def load_model(arti, name: str, dtype_str: str):
    path = str(ASSET_DIR / URDFS[name])
    m = arti.load_urdf(path, allow_mimic_joints=True)
    return m.to_float32() if dtype_str == "float32" else m


def bench_jvp_rollout(arti, at, torch, fwad, model, B: int, T: int, k: int, dt: float, dtype, reps: int):
    device = torch.device("cuda")
    ws = at.make_workspace(model, B, device=device)
    nv = model.nv
    q0 = torch.tensor(
        np.repeat(np.asarray(arti.neutral(model))[None], B * k, axis=0), device=device, dtype=dtype
    )
    v0 = torch.zeros(B * k, nv, device=device, dtype=dtype)
    tau = torch.zeros(B * k, nv, device=device, dtype=dtype)
    dq0 = torch.randn(B * k, nv, device=device, dtype=dtype) * 0.01
    dv0 = torch.zeros(B * k, nv, device=device, dtype=dtype)
    dtau = torch.randn(B * k, nv, device=device, dtype=dtype) * 0.01

    def run_once():
        with torch.no_grad(), fwad.dual_level(), at.tangent_group(k):
            q_d = fwad.make_dual(q0, dq0)
            v_d = fwad.make_dual(v0, dv0)
            tau_d = fwad.make_dual(tau, dtau)
            for _ in range(T):
                q_d, v_d = at.step(model, q_d, v_d, tau_d, dt, workspace=ws)
            return fwad.unpack_dual(q_d)[1]

    run_once()
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        run_once()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    return float(np.median(times)), peak_mb


def bench_vjp_rollout(arti, at, torch, model, B: int, T: int, dt: float, dtype, reps: int):
    device = torch.device("cuda")
    ws = at.make_workspace(model, B, device=device)
    nv = model.nv
    q0 = torch.tensor(
        np.repeat(np.asarray(arti.neutral(model))[None], B, axis=0), device=device, dtype=dtype
    )
    v0 = torch.zeros(B, nv, device=device, dtype=dtype)
    tau = torch.zeros(B, nv, device=device, dtype=dtype, requires_grad=True)

    def run_once():
        if tau.grad is not None:
            tau.grad = None
        q, v = q0, v0
        for _ in range(T):
            q, v = at.step(model, q, v, tau, dt, workspace=ws)
        loss = (q.pow(2).sum() + v.pow(2).sum()) / B
        loss.backward()

    run_once()
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        run_once()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    return float(np.median(times)), peak_mb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", default="g1", choices=list(URDFS.keys()))
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--horizons", default="20,50,100,200")
    parser.add_argument("--tangents", default="1,3,8")
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--no-jax", action="store_true", help="skip Articulus JAX columns")
    parser.add_argument("--jax-python", default=sys.executable,
                        help="Python interpreter with articulus.jax + jax installed")
    parser.add_argument("--out", default="", help="optional CSV output path")
    parser.add_argument("--markdown", action="store_true", help="print Markdown table")
    parser.add_argument(
        "--doc",
        default="",
        help="rewrite <!-- bench:begin jvp_vs_vjp --> ... <!-- bench:end jvp_vs_vjp --> in this Markdown file",
    )
    # Internal worker arguments for isolated JAX subprocesses
    parser.add_argument("--_jax-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--jax-mode", default="jvp", help=argparse.SUPPRESS)
    parser.add_argument("--jax-horizon", type=int, default=50, help=argparse.SUPPRESS)
    parser.add_argument("--jax-k", type=int, default=1, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._jax_worker:
        _run_jax_worker(args)
        return

    import torch
    import torch.autograd.forward_ad as fwad
    import articulus as arti
    import articulus.torch as at

    if not torch.cuda.is_available() or arti.cuda is None:
        sys.exit("CUDA GPU and articulus.cuda are required for jvp_vs_vjp_benchmark.py")

    use_jax = not args.no_jax
    if use_jax:
        ok, reason = _probe_jax(args.jax_python)
        if not ok:
            print(f"Note: articulus.jax GPU not available via {args.jax_python} ({reason}); "
                  f"skipping JAX columns.")
            use_jax = False

    tdtype = torch.float32 if args.dtype == "float32" else torch.float64
    model = load_model(arti, args.robot, args.dtype)
    horizons = [int(h.strip()) for h in args.horizons.split(",") if h.strip()]
    tangents = [int(k.strip()) for k in args.tangents.split(",") if k.strip()]

    rows = []
    print(f"GPU: {torch.cuda.get_device_name(0)}, robot={args.robot} (nv={model.nv}), B={args.batch}, dtype={args.dtype}")
    for T in horizons:
        vjp_ms, vjp_mb = bench_vjp_rollout(arti, at, torch, model, args.batch, T, args.dt, tdtype, args.reps)
        jax_vjp_ms = jax_vjp_mb = float("nan")
        if use_jax:
            gc.collect()
            torch.cuda.empty_cache()
            jax_vjp_ms, jax_vjp_mb = bench_jax_subprocess(
                args.jax_python, args.robot, args.batch, T, 1, args.dt, args.dtype, args.reps, "vjp"
            )
        print(f"T={T:4d} | Torch VJP: {vjp_ms:7.2f} ms, {vjp_mb:7.1f} MB"
              + (f" | JAX VJP: {jax_vjp_ms:7.2f} ms, {jax_vjp_mb:7.1f} MB" if use_jax else ""))
        for k in tangents:
            jvp_ms, jvp_mb = bench_jvp_rollout(
                arti, at, torch, fwad, model, args.batch, T, k, args.dt, tdtype, args.reps
            )
            jax_jvp_ms = jax_jvp_mb = float("nan")
            if use_jax:
                gc.collect()
                torch.cuda.empty_cache()
                jax_jvp_ms, jax_jvp_mb = bench_jax_subprocess(
                    args.jax_python, args.robot, args.batch, T, k, args.dt, args.dtype, args.reps, "jvp"
                )
            row = {
                "robot": args.robot,
                "nv": model.nv,
                "batch": args.batch,
                "horizon": T,
                "k": k,
                "dtype": args.dtype,
                "jvp_ms": jvp_ms,
                "jvp_mb": jvp_mb,
                "vjp_ms": vjp_ms,
                "vjp_mb": vjp_mb,
                "vram_ratio": vjp_mb / max(jvp_mb, 1e-6),
            }
            if use_jax:
                row["jax_jvp_ms"] = jax_jvp_ms
                row["jax_jvp_mb"] = jax_jvp_mb
                row["jax_vjp_ms"] = jax_vjp_ms
                row["jax_vjp_mb"] = jax_vjp_mb
                row["jax_vram_ratio"] = (
                    jax_vjp_mb / max(jax_jvp_mb, 1e-6)
                    if np.isfinite(jax_jvp_mb) and np.isfinite(jax_vjp_mb)
                    else float("nan")
                )
            rows.append(row)
            print(
                f"       | Torch JVP (k={k:2d}): {jvp_ms:7.2f} ms, {jvp_mb:7.1f} MB "
                f"({row['vram_ratio']:.1f}x)"
                + (
                    f" | JAX JVP: {jax_jvp_ms:7.2f} ms, {jax_jvp_mb:7.1f} MB ({row['jax_vram_ratio']:.1f}x)"
                    if use_jax
                    else ""
                )
            )

    if args.out:
        with open(args.out, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {args.out}")

    if args.markdown or args.doc:
        if use_jax:
            md_lines = [
                "| Horizon $T$ | Tangents $k$ | Torch JVP (ms) | Torch JVP VRAM (MB) | Torch VJP (ms) | Torch VJP VRAM (MB) | Torch VJP/JVP | JAX JVP (ms) | JAX JVP VRAM (MB) | JAX VJP (ms) | JAX VJP VRAM (MB) | JAX VJP/JVP |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for r in rows:
                md_lines.append(
                    f"| {r['horizon']} | {r['k']} | {r['jvp_ms']:.2f} | **{r['jvp_mb']:,.1f}** | "
                    f"{r['vjp_ms']:.2f} | {r['vjp_mb']:,.1f} | **{r['vram_ratio']:.1f}×** | "
                    f"{r['jax_jvp_ms']:.2f} | **{r['jax_jvp_mb']:,.1f}** | "
                    f"{r['jax_vjp_ms']:.2f} | {r['jax_vjp_mb']:,.1f} | **{r['jax_vram_ratio']:.1f}×** |"
                )
        else:
            md_lines = [
                "| Horizon $T$ | Tangents $k$ | JVP time (ms) | JVP VRAM (MB) | VJP time (ms) | VJP VRAM (MB) | VJP / JVP VRAM |",
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for r in rows:
                md_lines.append(
                    f"| {r['horizon']} | {r['k']} | {r['jvp_ms']:.2f} | **{r['jvp_mb']:,.1f}** | "
                    f"{r['vjp_ms']:.2f} | {r['vjp_mb']:,.1f} | **{r['vram_ratio']:.1f}×** |"
                )
        md_block = "\n".join(md_lines)
        if args.markdown:
            print("\n" + md_block)
        if args.doc:
            doc_path = pathlib.Path(args.doc)
            text = doc_path.read_text(encoding="utf-8")
            pattern = re.compile(
                r"(<!-- bench:begin jvp_vs_vjp -->\n).*?(<!-- bench:end jvp_vs_vjp -->)", re.S
            )
            if not pattern.search(text):
                sys.exit(f"Marker <!-- bench:begin jvp_vs_vjp --> not found in {doc_path}")
            updated = pattern.sub(rf"\g<1>{md_block}\n\g<2>", text, count=1)
            doc_path.write_text(updated, encoding="utf-8")
            print(f"Updated {doc_path} (block: jvp_vs_vjp)")


if __name__ == "__main__":
    main()
