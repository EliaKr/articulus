#!/usr/bin/env python3
"""Measure what the Python bindings, PyTorch, and JAX layers add on top of the C++ calls.

For every published C++ row of the six algorithms (RNEA, ABA, CRBA, Minv, constrained ABA, the
centroidal map and momentum), their dense derivatives, JVPs and VJPs, it times the same call
from Python, on the C++ benchmarks' nominal states (cross_library.py's make_states) and at
the C++ batch sizes 1, 16, 128 and 1024:

    Python-CPU       the scalar bindings (articulus.rnea(model, q, v, a, workspace=...)), one
                     robot; compared with the C++ "CPU" row
    Python-SIMD      articulus.batch on one thread; the C++ "SIMD" row
    Python-CUDA-f*   articulus.cuda on a Batch bound to resident CUDA tensors (no copies; the
                     results in fresh tensors); the C++ CUDA "compute" row
    torch-CPU        articulus.torch on CPU tensors, one thread; the C++ "SIMD" row
    torch-CUDA-f*    articulus.torch on CUDA tensors, resident; the C++ CUDA "compute" row
    jax-CPU          articulus.jax (jax.jit) on CPU arrays, one thread; the C++ "SIMD" row
    jax-CUDA-f*      articulus.jax (jax.jit) on CUDA arrays, resident; the C++ CUDA "compute" row

PyTorch's rows are the value rows (under no_grad), the VJP rows as the forward call plus
torch.autograd.grad with the C++ rows' cotangents (compared with the C++ "-vjp" row, which
also computes the value), and the JVP rows as the forward call on forward-mode dual tensors
(torch.autograd.forward_ad; compared with the "-jvp" row). articulus.torch has no dense
derivatives, so those rows are the bindings'. Every row is timed like the C++ rows: warmup,
then the median of --samples samples of about --sample-ms. CPU rows run on the core the
process is pinned to; the GPU is kept busy for 0.2 s before each CUDA row (an idle GPU's
clocks need that long to come up). Rows are written in the C++ CSV schema (family "overhead",
the Python backend, the C++ row name as algorithm); with --cpp-csv, the matching C++ rows of
the same machine are read and the overhead (Python minus C++, per call) is printed.

    PYTHONPATH=build/python taskset -c 1 python3 scripts/benchmarks/python_overhead.py \\
        --csv overhead.csv --cpp-csv cpp-results/
"""

from __future__ import annotations

import argparse
import collections
import csv
import glob
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CSV_FIELDS, import_articulus, load_model  # noqa: E402
from cross_library import FAMILIES as CROSS_LIBRARY_ROWS, VARIANTS, make_states, time_samples  # noqa: E402

ROBOTS = (1, 16, 128, 1024)
GPU_WARM_SECONDS = 0.2
# The Python backend -> the C++ backend it is compared with (CUDA: the precision's).
CPP_BACKEND = {"Python-CPU": "CPU", "Python-SIMD": "SIMD", "torch-CPU": "SIMD", "jax-CPU": "SIMD"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    parser.add_argument("--robots", nargs="+", type=int, default=list(ROBOTS))
    parser.add_argument("--surfaces", nargs="+", default=["bindings", "torch", "jax"],
                        choices=("bindings", "torch", "jax"))
    parser.add_argument("--devices", nargs="+", default=["cpu", "cuda"], choices=("cpu", "cuda"))
    parser.add_argument("--cuda-precisions", nargs="+", default=["float", "double"],
                        choices=("float", "double"))
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--sample-ms", type=float, default=2.0)
    parser.add_argument("--warmup-ms", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--extra-only", action="store_true",
                        help="skip the 16 cross-library rows on Python-SIMD / Python-CUDA-* / "
                        "torch-CPU / torch-CUDA-* / jax-CPU / jax-CUDA-* (already measured by "
                        "cross_library.py) and run only Python-CPU (B=1) plus the Articulus-only "
                        "rows (Constrained-ABA*, CMM-jvp/vjp, Centroidal-deriv)")
    parser.add_argument("--rows", nargs="+", default=None,
                        help="optional subset of row names to measure")
    parser.add_argument("--csv", help="write the rows to this CSV file")
    parser.add_argument("--cpp-csv", nargs="*", default=[],
                        help="C++ result CSVs (files or directories) of the same machine, for "
                        "the overhead summary")
    return parser.parse_args()


# ---- contacts --------------------------------------------------------------------------------


def benchmark_contacts(articulus, model, robot: str):
    """The C++ benchmarks' contacts (support/models.hpp add_benchmark_contacts), frames added to
    `model`: Go2's feet as points, the humanoids' soles as 6D contacts, Panda's flange as a point."""
    names = list(model.frame_names)

    def site(link):
        return names.index(link) if link in names else model.add_frame(
            f"articulus_benchmark_{link}", model.body_index(link))

    point, wrench = articulus.ContactKind.POINT, articulus.ContactKind.WRENCH
    if robot == "go2":
        return [(site(f"{leg}_foot"), point) for leg in ("FL", "FR", "RL", "RR")]
    if robot == "g1":
        placement = np.eye(4)
        placement[:3, 3] = (0.035, 0.0, -0.03)
        return [(model.add_frame(f"{side}_sole_link", model.body_index(f"{side}_ankle_roll_link"),
                                 placement), wrench) for side in ("left", "right")]
    if robot == "talos":
        return [(site(frame), wrench) for frame in ("left_sole_link", "right_sole_link")]
    return [(site("panda_ee"), point)]


# ---- the calls of every surface ----------------------------------------------------------------


class Inputs:
    """The C++ rows' inputs of one batch, float64 rows: states, tangents (the same direction
    for every tangent and cotangent, as cross_library.py's), and the contact set."""

    def __init__(self, articulus, model, contacts, states, dtype):
        cast = lambda x: np.ascontiguousarray(x, dtype=dtype)
        self.q, self.v, self.a, self.tau = (cast(x) for x in (states.q, states.v, states.a,
                                                             states.tau))
        self.d = cast(states.direction)
        self.contacts = contacts
        self.h_bar = cast(np.resize(states.direction[0], (states.q.shape[0], 6)))
        self.lambda_bar = cast(np.resize(states.direction[0],
                                         (states.q.shape[0], contacts.force_dimension)))


def scalar_calls(articulus, model, x: Inputs):
    A = articulus
    ws = (A.Workspace if x.q.dtype == np.float64 else A.Workspace32)(model)
    q, v, a, tau, d, cs = x.q[0], x.v[0], x.a[0], x.tau[0], x.d[0], x.contacts
    kw = {"workspace": ws}
    return {
        "RNEA": lambda: A.rnea(model, q, v, a, **kw),
        "ABA": lambda: A.aba(model, q, v, tau, **kw),
        "CRBA": lambda: A.crba(model, q, **kw),
        "Minv": lambda: A.inverse_mass_matrix(model, q, **kw),
        "RNEA-deriv": lambda: A.rnea_derivatives(model, q, v, a, mass_matrix=True, **kw),
        "ABA-deriv": lambda: A.aba_derivatives(model, q, v, tau, **kw),
        "RNEA-jvp": lambda: A.rnea_jvp(model, q, v, a, d, d, d, **kw),
        "ABA-jvp": lambda: A.aba_jvp(model, q, v, tau, d, d, d, **kw),
        "M-matvec": lambda: A.mass_matvec(model, q, d, **kw),
        "Minv-matvec": lambda: A.inverse_mass_matvec(model, q, d, **kw),
        "RNEA-vjp": lambda: A.rnea_vjp(model, q, v, a, d, **kw),
        "ABA-vjp": lambda: A.aba_vjp(model, q, v, tau, d, **kw),
        "M-matvec-vjp": lambda: A.mass_matvec_vjp(model, q, d, d, **kw),
        "Minv-matvec-vjp": lambda: A.inverse_mass_matvec_vjp(model, q, d, d, **kw),
        "Constrained-ABA": lambda: A.constrained_aba(model, cs, q, v, tau, **kw),
        "Constrained-ABA-jvp": lambda: A.constrained_aba_jvp(model, cs, q, v, tau, d, d, d,
                                                             **kw),
        "Constrained-ABA-vjp": lambda: A.constrained_aba_vjp(model, cs, q, v, tau, d,
                                                             lambda_bar=x.lambda_bar[0], **kw),
        "Constrained-ABA-deriv": lambda: A.constrained_aba_derivatives(model, cs, q, v, tau,
                                                                       **kw),
        "AG": lambda: A.centroidal_map(model, q, **kw),
        "CMM": lambda: A.centroidal_momentum(model, q, v, **kw),
        "CMM-jvp": lambda: A.centroidal_momentum_jvp(model, q, v, d, d, **kw),
        "CMM-vjp": lambda: A.centroidal_momentum_vjp(model, q, v, x.h_bar[0], **kw),
        "Centroidal-deriv": lambda: A.centroidal_dynamics_derivatives(model, q, v, a, **kw),
    }


def batch_calls(articulus, model, x: Inputs):
    B = articulus.batch
    ws = (B.BatchWorkspace if x.q.dtype == np.float64 else B.BatchWorkspace32)(
        model, x.q.shape[0], threads=1)
    q, v, a, tau, d, cs = x.q, x.v, x.a, x.tau, x.d, x.contacts
    return {
        "RNEA": lambda: B.rnea(ws, q, v, a),
        "ABA": lambda: B.aba(ws, q, v, tau),
        "CRBA": lambda: B.crba(ws, q),
        "Minv": lambda: B.inverse_mass_matrix(ws, q),
        "RNEA-deriv": lambda: B.rnea_derivatives(ws, q, v, a, mass_matrix=True),
        "ABA-deriv": lambda: B.aba_derivatives(ws, q, v, tau),
        "RNEA-jvp": lambda: B.rnea_jvp(ws, q, v, a, d, d, d),
        "ABA-jvp": lambda: B.aba_jvp(ws, q, v, tau, d, d, d),
        "M-matvec": lambda: B.mass_matvec(ws, q, d),
        "Minv-matvec": lambda: B.inverse_mass_matvec(ws, q, d),
        "RNEA-vjp": lambda: B.rnea_vjp(ws, q, v, a, d),
        "ABA-vjp": lambda: B.aba_vjp(ws, q, v, tau, d),
        "M-matvec-vjp": lambda: B.mass_matvec_vjp(ws, q, d, d),
        "Minv-matvec-vjp": lambda: B.inverse_mass_matvec_vjp(ws, q, d, d),
        "Constrained-ABA": lambda: B.constrained_aba(ws, cs, q, v, tau),
        "Constrained-ABA-jvp": lambda: B.constrained_aba_jvp(ws, cs, q, v, tau, d, d, d),
        "Constrained-ABA-vjp": lambda: B.constrained_aba_vjp(ws, cs, q, v, tau, d,
                                                             lambda_bar=x.lambda_bar),
        "Constrained-ABA-deriv": lambda: B.constrained_aba_derivatives(ws, cs, q, v, tau),
        "AG": lambda: B.centroidal_map(ws, q),
        "CMM": lambda: B.centroidal_momentum(ws, q, v),
        "CMM-jvp": lambda: B.centroidal_momentum_jvp(ws, q, v, d, d),
        "CMM-vjp": lambda: B.centroidal_momentum_vjp(ws, q, v, x.h_bar),
        "Centroidal-deriv": lambda: B.centroidal_dynamics_derivatives(ws, q, v, a),
    }


def cuda_calls(articulus, torch, model, x: Inputs):
    """articulus.cuda on two Batches bound to resident CUDA tensors (one with the contact set
    attached, which the other rows must not see), every tangent and cotangent the direction."""
    C = articulus.cuda
    double = x.q.dtype == np.float64
    device_model = (C.DeviceModel if double else C.DeviceModel32)(model)
    tensor = lambda a: torch.tensor(a, device="cuda")
    q, v, a, tau, d = (tensor(y) for y in (x.q, x.v, x.a, x.tau, x.d))
    robots = x.q.shape[0]
    plain = (C.Batch if double else C.Batch32)(device_model, model, robots)
    # Bound arrays may not overlap: every tangent and cotangent its own copy of the direction.
    directions = {name: d.clone() for name in ("dq", "dv", "da", "dtau", "tau_bar", "a_bar")}
    plain.bind(q=q, v=v, a=a, tau=tau, **directions)
    plain.upload_cotangents_cuda(y_bar=d)
    contact = (C.Batch if double else C.Batch32)(device_model, model, robots)
    contact.upload_contacts(x.contacts)
    contact_directions = {name: d.clone() for name in ("dq", "dv", "dtau")}
    contact.bind(q=q, v=v, a=a, tau=tau, **contact_directions)
    h_bar, lambda_bar = tensor(x.h_bar), tensor(x.lambda_bar)
    # alive as long as the calls
    keep = (device_model, q, v, a, tau, d, directions, contact_directions)
    calls = {
        "RNEA": lambda: C.rnea_cuda(plain),
        "ABA": lambda: C.aba_cuda(plain),
        "CRBA": lambda: C.crba_cuda(plain),
        "Minv": lambda: C.inverse_mass_matrix_cuda(plain),
        "RNEA-deriv": lambda: C.rnea_derivatives_cuda(plain, mass_matrix=True),
        "ABA-deriv": lambda: C.aba_derivatives_cuda(plain),
        "RNEA-jvp": lambda: C.rnea_jvp_cuda(plain),
        "ABA-jvp": lambda: C.aba_jvp_cuda(plain),
        "M-matvec": lambda: C.mass_matvec_cuda(plain),
        "Minv-matvec": lambda: C.inverse_mass_matvec_cuda(plain),
        "RNEA-vjp": lambda: C.rnea_vjp_cuda(plain),
        "ABA-vjp": lambda: C.aba_vjp_cuda(plain),
        "M-matvec-vjp": lambda: C.mass_matvec_vjp_cuda(plain),
        "Minv-matvec-vjp": lambda: C.inverse_mass_matvec_vjp_cuda(plain),
        "Constrained-ABA": lambda: C.constrained_aba_cuda(contact),
        "Constrained-ABA-jvp": lambda: C.constrained_aba_jvp_cuda(contact),
        "Constrained-ABA-vjp": lambda: C.constrained_aba_vjp_cuda(contact, d,
                                                                  lambda_bar=lambda_bar),
        "Constrained-ABA-deriv": lambda: C.constrained_aba_derivatives_cuda(contact),
        "AG": lambda: C.centroidal_map_cuda(plain),
        "CMM": lambda: C.centroidal_momentum_cuda(plain),
        "CMM-jvp": lambda: C.centroidal_momentum_jvp_cuda(plain),
        "CMM-vjp": lambda: C.centroidal_momentum_vjp_cuda(plain, h_bar),
        "Centroidal-deriv": lambda: C.centroidal_dynamics_derivatives_cuda(plain),
    }
    calls["_keep"] = keep
    return calls


def torch_calls(articulus, torch, model, x: Inputs, device: str, floating: bool):
    """articulus.torch: value rows under no_grad, VJP rows as the forward call and
    torch.autograd.grad with the cotangents, JVP rows on forward-mode dual inputs. The
    configuration is built once (a floating base as an SE3 block); its joints carry the
    configuration's tangent and cotangent."""
    import articulus.torch as at
    import torch.autograd.forward_ad as fwad

    tensor = lambda a: torch.tensor(a, device=device)
    q, v, a, tau, d = (tensor(y) for y in (x.q, x.v, x.a, x.tau, x.d))
    h_bar, lambda_bar = tensor(x.h_bar), tensor(x.lambda_bar)
    cs = x.contacts
    threads = {"threads": 1} if device == "cpu" else {}
    jv = 6 if floating else 0

    def configuration(joints):
        if not floating:
            return joints
        return at.Configuration.from_blocks(model, at.SE3.from_value(q[:, :7].contiguous()),
                                            joints)

    joints0 = q[:, 7:].contiguous() if floating else q

    def value(f):
        def call():
            with torch.no_grad():
                return f(configuration(joints0))
        return call

    def vjp(f, *extra, bars):
        """f(config, *extra) -> output(s); the cotangent of every input but the SE3 base."""
        def call():
            joints = joints0.detach().requires_grad_(True)
            inputs = [e.detach().requires_grad_(True) for e in extra]
            out = f(configuration(joints), *inputs)
            outs = out if isinstance(out, tuple) else (out,)
            return torch.autograd.grad(outs, [joints, *inputs], bars)
        return call

    def jvp(f, *extra):
        """f(config, *extra) on duals with the direction as every tangent."""
        def call():
            with fwad.dual_level():
                joints = fwad.make_dual(joints0, d[:, jv:].contiguous() if floating else d)
                duals = [fwad.make_dual(e, d) for e in extra]
                out = f(configuration(joints), *duals)
                outs = out if isinstance(out, tuple) else (out,)
                return tuple(fwad.unpack_dual(o).tangent for o in outs)
        return call

    m = model
    return {
        "RNEA": value(lambda c: at.rnea(m, c, v, a, **threads)),
        "ABA": value(lambda c: at.aba(m, c, v, tau, **threads)),
        "M-matvec": value(lambda c: at.mass_matvec(m, c, d, **threads)),
        "Minv-matvec": value(lambda c: at.inverse_mass_matvec(m, c, d, **threads)),
        "Constrained-ABA": value(lambda c: at.constrained_aba(m, cs, c, v, tau, **threads)),
        "AG": value(lambda c: at.centroidal_map(m, c, **threads)),
        "CMM": value(lambda c: at.centroidal_momentum(m, c, v, **threads)),
        "RNEA-jvp": jvp(lambda c, v_, a_: at.rnea(m, c, v_, a_, **threads), v, a),
        "ABA-jvp": jvp(lambda c, v_, t_: at.aba(m, c, v_, t_, **threads), v, tau),
        "Constrained-ABA-jvp": jvp(
            lambda c, v_, t_: at.constrained_aba(m, cs, c, v_, t_, **threads), v, tau),
        "CMM-jvp": jvp(lambda c, v_: at.centroidal_momentum(m, c, v_, **threads), v),
        "RNEA-vjp": vjp(lambda c, v_, a_: at.rnea(m, c, v_, a_, **threads), v, a, bars=(d,)),
        "ABA-vjp": vjp(lambda c, v_, t_: at.aba(m, c, v_, t_, **threads), v, tau, bars=(d,)),
        "M-matvec-vjp": vjp(lambda c, x_: at.mass_matvec(m, c, x_, **threads), d, bars=(d,)),
        "Minv-matvec-vjp": vjp(lambda c, x_: at.inverse_mass_matvec(m, c, x_, **threads), d,
                               bars=(d,)),
        "Constrained-ABA-vjp": vjp(
            lambda c, v_, t_: at.constrained_aba(m, cs, c, v_, t_, **threads), v, tau,
            bars=(d, lambda_bar)),
        "CMM-vjp": vjp(lambda c, v_: at.centroidal_momentum(m, c, v_, **threads), v,
                       bars=(h_bar,)),
    }


def jax_calls(articulus, jax, model, x: Inputs, device: str, floating: bool):
    """articulus.jax (jax.jit): value rows, analytical dense derivatives, jax.jvp and jax.vjp
    rows on resident CPU or GPU JAX arrays."""
    import articulus.jax as aj
    jnp = jax.numpy

    kind = "gpu" if device == "cuda" else "cpu"
    dev = jax.devices(kind)[0]
    dtype = x.q.dtype
    put = lambda arr: jax.device_put(np.ascontiguousarray(arr, dtype=dtype), dev)
    q, v, a, tau, d = (put(y) for y in (x.q, x.v, x.a, x.tau, x.d))
    h_bar, lambda_bar = put(x.h_bar), put(x.lambda_bar)
    cs = x.contacts
    m = model
    nv = v.shape[1]
    eye_nv = jax.device_put(np.eye(nv, dtype=dtype), dev)
    threads = 1

    def cfg_val(q_arr):
        if not floating:
            return q_arr
        return aj.Configuration.from_q(m, q_arr)

    def cfg_tan(q_arr, dq_arr):
        if not floating:
            return q_arr + dq_arr
        base = aj.SE3.from_value(q_arr[..., :7]).integrate(dq_arr[..., :6])
        return aj.Configuration.from_blocks(m, base, q_arr[..., 7:] + dq_arr[..., 6:])

    def _minv(q_):
        def col(e):
            e_b = jnp.broadcast_to(e, (q_.shape[0], nv))
            return aj.inverse_mass_matvec(m, cfg_val(q_), e_b, threads=threads)
        return jax.vmap(col, out_axes=-1)(eye_nv)

    fn_rnea = jax.jit(lambda q_, v_, a_: aj.rnea(m, cfg_val(q_), v_, a_, threads=threads))
    fn_aba = jax.jit(lambda q_, v_, t_: aj.aba(m, cfg_val(q_), v_, t_, threads=threads))
    fn_crba = jax.jit(lambda q_: aj.crba(m, cfg_val(q_), threads=threads))
    fn_minv = jax.jit(_minv)
    fn_rnea_deriv = jax.jit(lambda q_, v_, a_: aj.rnea_derivatives(
        m, cfg_val(q_), v_, a_, mass_matrix=True, threads=threads))
    fn_aba_deriv = jax.jit(lambda q_, v_, t_: aj.aba_derivatives(
        m, cfg_val(q_), v_, t_, threads=threads)[:3])
    fn_mvp = jax.jit(lambda q_, x_: aj.mass_matvec(m, cfg_val(q_), x_, threads=threads))
    fn_minvvp = jax.jit(lambda q_, x_: aj.inverse_mass_matvec(m, cfg_val(q_), x_, threads=threads))
    fn_caba = jax.jit(lambda q_, v_, t_: aj.constrained_aba(
        m, cs, cfg_val(q_), v_, t_, threads=threads))
    fn_ag = jax.jit(lambda q_: aj.centroidal_map(m, cfg_val(q_), threads=threads))
    fn_cmm = jax.jit(lambda q_, v_: aj.centroidal_momentum(m, cfg_val(q_), v_, threads=threads))

    def _rnea_jvp(q_, v_, a_, d_):
        z = jnp.zeros_like(v_)
        return jax.jvp(lambda dq, dv, da: aj.rnea(m, cfg_tan(q_, dq), dv, da, threads=threads),
                       (z, v_, a_), (d_, d_, d_))

    def _aba_jvp(q_, v_, t_, d_):
        z = jnp.zeros_like(v_)
        return jax.jvp(lambda dq, dv, dt: aj.aba(m, cfg_tan(q_, dq), dv, dt, threads=threads),
                       (z, v_, t_), (d_, d_, d_))

    def _caba_jvp(q_, v_, t_, d_):
        z = jnp.zeros_like(v_)
        return jax.jvp(
            lambda dq, dv, dt: aj.constrained_aba(m, cs, cfg_tan(q_, dq), dv, dt, threads=threads),
            (z, v_, t_), (d_, d_, d_))

    def _cmm_jvp(q_, v_, d_):
        z = jnp.zeros_like(v_)
        return jax.jvp(
            lambda dq, dv: aj.centroidal_momentum(m, cfg_tan(q_, dq), dv, threads=threads),
            (z, v_), (d_, d_))

    def _rnea_vjp(q_, v_, a_, bar):
        z = jnp.zeros_like(v_)
        out, pb = jax.vjp(lambda dq, dv, da: aj.rnea(m, cfg_tan(q_, dq), dv, da, threads=threads),
                          z, v_, a_)
        return (out, *pb(bar))

    def _aba_vjp(q_, v_, t_, bar):
        z = jnp.zeros_like(v_)
        out, pb = jax.vjp(lambda dq, dv, dt: aj.aba(m, cfg_tan(q_, dq), dv, dt, threads=threads),
                          z, v_, t_)
        return (out, *pb(bar))

    def _mvp_vjp(q_, x_, bar):
        z = jnp.zeros_like(x_)
        out, pb = jax.vjp(lambda dq, dx: aj.mass_matvec(m, cfg_tan(q_, dq), dx, threads=threads),
                          z, x_)
        return (out, *pb(bar))

    def _minvvp_vjp(q_, x_, bar):
        z = jnp.zeros_like(x_)
        out, pb = jax.vjp(
            lambda dq, dx: aj.inverse_mass_matvec(m, cfg_tan(q_, dq), dx, threads=threads),
            z, x_)
        return (out, *pb(bar))

    def _caba_vjp(q_, v_, t_, a_bar, l_bar):
        z = jnp.zeros_like(v_)
        out, pb = jax.vjp(
            lambda dq, dv, dt: aj.constrained_aba(m, cs, cfg_tan(q_, dq), dv, dt, threads=threads),
            z, v_, t_)
        return (out, *pb((a_bar, l_bar)))

    def _cmm_vjp(q_, v_, bar):
        z = jnp.zeros_like(v_)
        out, pb = jax.vjp(
            lambda dq, dv: aj.centroidal_momentum(m, cfg_tan(q_, dq), dv, threads=threads),
            z, v_)
        return (out, *pb(bar))

    fn_rnea_jvp = jax.jit(_rnea_jvp)
    fn_aba_jvp = jax.jit(_aba_jvp)
    fn_caba_jvp = jax.jit(_caba_jvp)
    fn_cmm_jvp = jax.jit(_cmm_jvp)
    fn_rnea_vjp = jax.jit(_rnea_vjp)
    fn_aba_vjp = jax.jit(_aba_vjp)
    fn_mvp_vjp = jax.jit(_mvp_vjp)
    fn_minvvp_vjp = jax.jit(_minvvp_vjp)
    fn_caba_vjp = jax.jit(_caba_vjp)
    fn_cmm_vjp = jax.jit(_cmm_vjp)

    last = [None]

    def wrap(fn, *fn_args):
        def call():
            last[0] = fn(*fn_args)
            return last[0]
        return call

    def jax_sync():
        if last[0] is not None:
            jax.block_until_ready(last[0])

    calls = {
        "RNEA": wrap(fn_rnea, q, v, a),
        "ABA": wrap(fn_aba, q, v, tau),
        "CRBA": wrap(fn_crba, q),
        "Minv": wrap(fn_minv, q),
        "RNEA-deriv": wrap(fn_rnea_deriv, q, v, a),
        "ABA-deriv": wrap(fn_aba_deriv, q, v, tau),
        "M-matvec": wrap(fn_mvp, q, d),
        "Minv-matvec": wrap(fn_minvvp, q, d),
        "Constrained-ABA": wrap(fn_caba, q, v, tau),
        "AG": wrap(fn_ag, q),
        "CMM": wrap(fn_cmm, q, v),
        "RNEA-jvp": wrap(fn_rnea_jvp, q, v, a, d),
        "ABA-jvp": wrap(fn_aba_jvp, q, v, tau, d),
        "Constrained-ABA-jvp": wrap(fn_caba_jvp, q, v, tau, d),
        "CMM-jvp": wrap(fn_cmm_jvp, q, v, d),
        "RNEA-vjp": wrap(fn_rnea_vjp, q, v, a, d),
        "ABA-vjp": wrap(fn_aba_vjp, q, v, tau, d),
        "M-matvec-vjp": wrap(fn_mvp_vjp, q, d, d),
        "Minv-matvec-vjp": wrap(fn_minvvp_vjp, q, d, d),
        "Constrained-ABA-vjp": wrap(fn_caba_vjp, q, v, tau, d, lambda_bar),
        "CMM-vjp": wrap(fn_cmm_vjp, q, v, h_bar),
    }
    return calls, jax_sync


# ---- main ------------------------------------------------------------------------------------


def cpp_rows(paths) -> dict:
    """{(model, pose, precision, backend, robots, algorithm): median ns per batch} of the
    "compute" rows of the given C++ CSVs (several reps: the median)."""
    files = []
    for path in paths:
        files += sorted(glob.glob(os.path.join(path, "**", "*.csv"), recursive=True)) \
            if os.path.isdir(path) else [path]
    samples = collections.defaultdict(list)
    for name in files:
        with open(name, newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("mode") != "compute" or not row.get("ns_per_batch"):
                    continue
                key = (row["model"], row["pose"], row["precision"], row["backend"],
                       int(row["robots"]), row["algorithm"])
                samples[key].append(float(row["ns_per_batch"]))
    return {key: float(np.median(values)) for key, values in samples.items()}


def main():
    args = parse_args()
    articulus = import_articulus()
    torch = None
    if "torch" in args.surfaces or ("bindings" in args.surfaces and "cuda" in args.devices):
        import torch
        torch.set_num_threads(1)
    jax = None
    have_jax_cuda = False
    if "jax" in args.surfaces:
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")
        os.environ.setdefault(
            "XLA_FLAGS",
            "--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUDNN,CUSTOM_CALL,CONDITIONAL",
        )
        try:
            import jax as _jax
            _jax.config.update("jax_enable_x64", True)
            jax = _jax
            try:
                have_jax_cuda = bool(jax.devices("gpu"))
            except RuntimeError:
                have_jax_cuda = False
        except ImportError:
            print("Note: jax not installed; skipping jax overhead surface.", flush=True)
            jax = None
    have_cuda = (torch is not None and torch.cuda.is_available()
                 and articulus.cuda is not None and articulus.cuda.is_available())
    any_cuda = have_cuda or (have_jax_cuda and articulus.cuda is not None
                             and articulus.cuda.is_available())
    handle = open(args.csv, "w", newline="") if args.csv else None
    writer = csv.writer(handle) if handle else None
    if writer:
        writer.writerow(CSV_FIELDS)
    measured = []

    def record(variant, pose, precision, backend, robots, row, seconds):
        ns = seconds * 1e9
        measured.append((variant, pose, precision, backend, robots, row, ns))
        print(f"RESULT model={variant} precision={precision} backend={backend} robots={robots} "
              f"row={row} ns_per_call={ns:.1f}", flush=True)
        if writer:
            writer.writerow(["overhead", variant, pose, precision, "", backend, robots, row,
                             "compute", f"{ns:.10g}", f"{ns / robots:.10g}", ""])
            handle.flush()

    def run(variant, pose, precision, backend, robots, calls, sync=None):
        from adapters import capture_cuda_graph
        use_graph = backend.startswith("torch-CUDA-")
        for row, call in calls.items():
            if row.startswith("_"):
                continue
            if args.rows is not None and row not in args.rows:
                continue
            if args.extra_only and backend != "Python-CPU" and row in CROSS_LIBRARY_ROWS:
                continue
            captured = None
            timed = call
            try:
                call()
                if sync:
                    sync()
                if use_graph:
                    captured = capture_cuda_graph(torch, call, [], label=f"{backend} {row}")
                    if captured is not None:
                        timed = captured[0].replay
                if sync and "CUDA" in backend:
                    end = time.perf_counter() + GPU_WARM_SECONDS
                    while time.perf_counter() < end:
                        timed()
                    sync()
            except Exception as error:   # not available for this model (mimic joints, ...)
                print(f"SKIP {variant} {precision} {backend} robots={robots} {row}: "
                      f"{type(error).__name__}: {str(error).splitlines()[0][:160]}", flush=True)
                continue
            seconds = time_samples(timed, sync or (lambda: None), args.samples, args.sample_ms,
                                   args.warmup_ms)
            record(variant, pose, precision, backend, robots, row, seconds)
            del captured

    sync = torch.cuda.synchronize if have_cuda else None
    for variant in args.models:
        urdf, floating = VARIANTS[variant]
        robot = variant.split("-")[0]
        pose = "standing" if robot == "go2" else "neutral"
        precisions = []
        if "cpu" in args.devices:
            precisions.append(("cpu", "double"))
        if "cuda" in args.devices and any_cuda:
            precisions += [("cuda", p) for p in args.cuda_precisions]
        for device, precision in precisions:
            double_model = load_model(articulus, urdf, "double", floating_base=floating)
            contacts = benchmark_contacts(articulus, double_model, robot)
            model = double_model if precision == "double" else double_model.to_float32()
            contact_set = (articulus.ContactSet if precision == "double"
                           else articulus.ContactSet32)(model, contacts)
            dtype = np.float64 if precision == "double" else np.float32
            tag = "f64" if precision == "double" else "f32"
            for robots in args.robots:
                states = make_states(articulus, double_model, robot, "nominal", robots, args.seed)
                x = Inputs(articulus, model, contact_set, states, dtype)
                if device == "cpu":
                    if "bindings" in args.surfaces:
                        if robots == 1:
                            run(variant, pose, precision, "Python-CPU", 1,
                                scalar_calls(articulus, model, x))
                        run(variant, pose, precision, "Python-SIMD", robots,
                            batch_calls(articulus, model, x))
                    if "torch" in args.surfaces:
                        run(variant, pose, precision, "torch-CPU", robots,
                            torch_calls(articulus, torch, model, x, "cpu", floating))
                    if "jax" in args.surfaces and jax is not None:
                        j_calls, j_sync = jax_calls(articulus, jax, model, x, "cpu", floating)
                        run(variant, pose, precision, "jax-CPU", robots, j_calls, j_sync)
                else:
                    if "bindings" in args.surfaces and have_cuda:
                        run(variant, pose, precision, f"Python-CUDA-{tag}", robots,
                            cuda_calls(articulus, torch, model, x), sync)
                    if "torch" in args.surfaces and have_cuda:
                        run(variant, pose, precision, f"torch-CUDA-{tag}", robots,
                            torch_calls(articulus, torch, model, x, "cuda", floating), sync)
                    if "jax" in args.surfaces and jax is not None and have_jax_cuda:
                        j_calls, j_sync = jax_calls(articulus, jax, model, x, "cuda", floating)
                        run(variant, pose, precision, f"jax-CUDA-{tag}", robots, j_calls, j_sync)
            if jax is not None:
                import articulus.jax as aj
                aj.clear_traced_objects_cache()
                jax.clear_caches()
    if handle:
        handle.close()

    cpp = cpp_rows(args.cpp_csv) if args.cpp_csv else {}
    if not cpp:
        return
    print()
    print("| Model | Precision | Python backend | Robots | Row | Python ns/call | C++ ns/call "
          "| Overhead ns/call |")
    print("|---|---|---|---:|---|---:|---:|---:|")
    for variant, pose, precision, backend, robots, row, ns in measured:
        cpp_backend = CPP_BACKEND.get(backend) or "CUDA-" + backend.rsplit("-", 1)[1]
        reference = cpp.get((variant, pose, precision, cpp_backend, robots, row))
        if reference is None:
            continue
        print(f"| {variant} | {precision} | {backend} | {robots} | {row} | {ns:.0f} "
              f"| {reference:.0f} | {ns - reference:.0f} |")


if __name__ == "__main__":
    main()
