#!/usr/bin/env python3
"""Reproducible benchmark comparing forward-mode JVP (`tangent_group(k)`, zero autograd tape)
against reverse-mode VJP (BPTT) for wall-clock time and peak GPU VRAM across horizons and k.

Example:
    python scripts/benchmarks/jvp_vs_vjp_benchmark.py --robot g1 --batch 1024 --horizons 20,50,100 --tangents 1,3,8
"""
from __future__ import annotations

import argparse
import csv
import gc
import pathlib
import re
import sys
import time

import numpy as np
import torch
import torch.autograd.forward_ad as fwad

import articulus as arti
import articulus.torch as at

ASSET_DIR = pathlib.Path(__file__).resolve().parents[2] / "assets" / "urdf"
URDFS = {
    "panda": "panda/panda.urdf",
    "go2": "go2/go2.urdf",
    "g1": "g1/g1_23dof.urdf",
    "talos": "talos/talos.urdf",
}


def load_model(name: str, dtype_str: str):
    path = str(ASSET_DIR / URDFS[name])
    m = arti.load_urdf(path, allow_mimic_joints=True)
    return m.to_float32() if dtype_str == "float32" else m


def bench_jvp_rollout(model, B: int, T: int, k: int, dt: float, dtype: torch.dtype, reps: int):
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


def bench_vjp_rollout(model, B: int, T: int, dt: float, dtype: torch.dtype, reps: int):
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
    parser.add_argument("--out", default="", help="optional CSV output path")
    parser.add_argument("--markdown", action="store_true", help="print Markdown table")
    parser.add_argument(
        "--doc",
        default="",
        help="rewrite <!-- bench:begin jvp_vs_vjp --> ... <!-- bench:end jvp_vs_vjp --> in this Markdown file",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available() or arti.cuda is None:
        sys.exit("CUDA GPU and articulus.cuda are required for jvp_vs_vjp_benchmark.py")

    tdtype = torch.float32 if args.dtype == "float32" else torch.float64
    model = load_model(args.robot, args.dtype)
    horizons = [int(h.strip()) for h in args.horizons.split(",") if h.strip()]
    tangents = [int(k.strip()) for k in args.tangents.split(",") if k.strip()]

    rows = []
    print(f"GPU: {torch.cuda.get_device_name(0)}, robot={args.robot} (nv={model.nv}), B={args.batch}, dtype={args.dtype}")
    for T in horizons:
        vjp_ms, vjp_mb = bench_vjp_rollout(model, args.batch, T, args.dt, tdtype, args.reps)
        print(f"T={T:4d} | VJP (1 scalar loss): {vjp_ms:7.2f} ms, {vjp_mb:7.1f} MB")
        for k in tangents:
            jvp_ms, jvp_mb = bench_jvp_rollout(model, args.batch, T, k, args.dt, tdtype, args.reps)
            rows.append(
                {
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
            )
            print(
                f"       | JVP (k={k:2d} tangents): {jvp_ms:7.2f} ms, {jvp_mb:7.1f} MB "
                f"({rows[-1]['vram_ratio']:.1f}x less VRAM than VJP)"
            )

    if args.out:
        with open(args.out, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {args.out}")

    if args.markdown or args.doc:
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
