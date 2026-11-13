#!/usr/bin/env python3
"""Backward-pass-only comparison: GRiD's torch autograd vs Articulus's analytic VJPs.

GRiD ships a genuinely mature ``grid_rbd.torch``/``grid_rbd.jax`` layer (autograd.Function /
custom_vjp, CUDA-graph capture, model-version staleness guards, sysID derivatives, MuJoCo
convention support). But its backward pass is NOT a matrix-free VJP: per its own docstring in
``grid_rbd/torch/__init__.py`` ("GRiD emits the FULL analytic per-timestep Jacobian; torch
autograd needs vTJ. Each backward calls the gradient op ... then bmm's the upstream grad against
it") and ``grid_rbd/_vjp_common.py``'s ``vjp_backward``, every backward call first builds the
dense per-robot Jacobian (``*_gradient``, shape ``(B, NV, 2*NV)``) and then contracts it with the
incoming cotangent via a batched multiply-sum. That is "form the Jacobian, then multiply" --
O(nv^2) work and an O(nv^2) buffer written and read every call -- the same computational shape as
Pinocchio's ``computeABADerivatives`` plus a matvec.

Articulus's ``aba_vjp``/``rnea_vjp`` never materialize that dense object: one O(nv) reverse tree
pass returns the cotangent directly (the textbook reverse-mode-AD argument -- an exact VJP should
cost a small constant times the forward pass, not a matrix's worth more). This script isolates
backward-pass wall time only (forward runs once, untimed; backward is replayed with
``retain_graph=True`` so only the backward kernels are re-executed) across robots of increasing nv
(go2 nv=18, g1 nv=29, talos_reduced nv=36) to see whether that asymptotic gap shows up in
practice, rather than assuming it from the big-O argument alone.

Comparison scope and asymmetries (recorded, not worked around):

  * ABA / forward_dynamics: both sides differentiate all three inputs (q, qd, tau/u), so this is
    the primary, fully-apples-to-apples comparison.
  * RNEA / inverse_dynamics: GRiD's analytic gradient only covers (q, qd) -- qdd and f_ext are
    explicitly non-differentiated inputs on its autograd.Function (see
    ``InverseDynamicsFn.backward`` returning ``None`` for them). Articulus's ``rnea_vjp`` returns
    all three (q_bar, v_bar, a_bar) in the same pass. RNEA is reported for completeness, but only
    (q, qd) gradients are checked against GRiD.
  * The ``q`` cotangent is skipped in the numeric cross-check on both operations: GRiD's ``q.grad``
    is pulled back into AMBIENT quaternion space (``_quaternion_cotangent``, since its leaf ``q``
    tensor is nq-wide), while Articulus's ``q_bar`` is the TANGENT-space (nv-wide, local SO(3))
    cotangent -- both are valid VJPs, just expressed in different coordinate charts for the
    floating-base quaternion block, and comparing them directly needs the same pullback applied to
    one side first. ``tau_bar``/``u.grad`` and ``v_bar``/``qd.grad`` are both nv-wide tangent
    vectors on both sides and are checked directly (in GRiD's tangent order, ``grid_permutation``).

Requires torch installed in GRiD's own venv for the "grid" backend (a separate optional extra from
the base numpy install used by ``grid_benchmark.py``):

    /path/to/GRiD/.venv/bin/pip install torch

Typical use (GRiD's own venv python, with Articulus's build on PYTHONPATH):

    PYTHONPATH=build-python/python /path/to/GRiD/.venv/bin/python3 \\
        scripts/benchmarks/grid_backward_benchmark.py --precision float --robots 16 1024
"""

from __future__ import annotations

import argparse
import gc
import time

import numpy as np

from common import (URDFS, Results, add_common_arguments, check_options, checksum,
                    load_model, precision_dtype, random_states, requested_precisions,
                    time_operation)
from grid_benchmark import (articulus_q_to_grid, floating_swap, grid_permutation, make_states,
                            require_imports)

MODELS = ("go2", "g1", "talos_reduced")
OPERATIONS = ("ABA", "RNEA")
TORCH_ALGORITHM_LIST = [
    "inverse_dynamics",
    "aba",
    "forward_dynamics",
    "minv",
    "forward_dynamics_gradient",
    "inverse_dynamics_gradient",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Time GRiD-torch's autograd backward against Articulus's analytic VJPs."
    )
    add_common_arguments(parser, MODELS, [1, 16, 64, 256, 1024, 4096], 20, 100)
    parser.add_argument(
        "--backend", choices=("grid", "cuda", "simd", "all"), default="all",
        help="'cuda' and 'simd' both mean Articulus; 'all' runs GRiD-torch + both",
    )
    parser.add_argument("--simd-threads", nargs="+", type=int, default=[1, 16])
    parser.add_argument("--force-rebuild", action="store_true")
    return parser.parse_args()


def require_torch():
    try:
        import torch
    except ImportError as error:  # pragma: no cover - depends on the benchmark environment
        raise SystemExit(
            "torch is not installed in this (GRiD) venv; the 'grid' backend here needs GRiD's "
            "optional torch extra: /path/to/GRiD/.venv/bin/pip install torch"
        ) from error
    if not torch.cuda.is_available():
        raise SystemExit("torch has no CUDA device available in this venv")
    return torch


# ---- GRiD-torch backward timing --------------------------------------------


def grid_backward_leaves(articulus, model, robots: int, dtype: np.dtype, seed: int,
                          perm: np.ndarray, torch) -> dict:
    """Same random states as grid_benchmark.make_states, but materialized as CUDA torch leaf
    tensors in GRiD's own batch-first / [linear;angular] / [px,py,pz,qx,qy,qz,qw] layout."""
    q, v, a, u = random_states(articulus, model, robots, seed)
    q_grid = articulus_q_to_grid(q, perm).astype(dtype, copy=False)
    qd_grid = v[:, perm].astype(dtype, copy=False)
    qdd_grid = a[:, perm].astype(dtype, copy=False)
    u_grid = u[:, perm].astype(dtype, copy=False)

    torch_dtype = torch.float32 if dtype == np.float32 else torch.float64

    def leaf(array, requires_grad):
        t = torch.as_tensor(np.ascontiguousarray(array), dtype=torch_dtype, device="cuda")
        return t.requires_grad_(requires_grad) if requires_grad else t

    return {
        "q": leaf(q_grid, True),
        "qd": leaf(qd_grid, True),
        "qdd": leaf(qdd_grid, False),
        "u": leaf(u_grid, True),
    }


def time_grid_backward(forward_fn, warmup: int, iterations: int, torch) -> float:
    """Run forward ONCE (untimed), then replay only the backward kernels ``warmup + iterations``
    times via ``retain_graph=True`` -- the graph (and all of forward's work) is built exactly once,
    so every timed call re-executes only the backward gradient-kernel + contraction, isolating
    backward cost the same way the rest of this benchmark suite isolates one operation's cost.

    ``backward(retain_graph=True)`` ACCUMULATES into every leaf's ``.grad`` on each call, so the
    leaves used here are for timing only -- never read their ``.grad`` afterwards (it is the sum
    of warmup+iterations identical gradients, not one clean VJP); the correctness check below
    always uses a separate, single-call forward+backward on fresh leaves instead."""
    out = forward_fn()
    loss = out.sum()
    for _ in range(warmup):
        loss.backward(retain_graph=True)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        loss.backward(retain_graph=True)
    torch.cuda.synchronize()
    return 1.0e6 * (time.perf_counter() - start) / iterations


def grid_backward_once(forward_fn) -> None:
    """One clean forward + backward call (no retain_graph, no accumulation) purely to populate
    ``.grad`` for the correctness check -- kept separate from ``time_grid_backward``'s leaves."""
    forward_fn().sum().backward()


def run_grid_torch(args, results_out: Results, grid_rbd, articulus, model_name: str,
                   precision: str,
                   articulus_model) -> tuple[dict[int, dict[str, dict]], np.ndarray]:
    """GRiD's gradients per batch size, and its tangent order (``grid_permutation``)."""
    torch = require_torch()
    dtype = precision_dtype(precision)
    handle = grid_rbd.register_robot(
        name=f"{model_name}_articulus_backward_bench",
        urdf_path=str(URDFS[model_name]),
        floating_base=True,
        max_batch_size=max(args.robots),
        dtype="float32" if precision == "float" else "float64",
        backend="torch",
        algorithm_list=TORCH_ALGORITHM_LIST,
        force_rebuild=args.force_rebuild,
    )
    if handle.num_joints != articulus_model.nq or handle.num_vel != articulus_model.nv:
        raise RuntimeError(
            f"{model_name}: GRiD dimensions ({handle.num_joints}, {handle.num_vel}) differ "
            f"from Articulus ({articulus_model.nq}, {articulus_model.nv})"
        )
    perm = grid_permutation(articulus_model, handle)
    results: dict[int, dict[str, dict]] = {}
    for robots in args.robots:
        results[robots] = {}

        timing_leaves = grid_backward_leaves(articulus, articulus_model, robots, dtype,
                                              args.seed, perm, torch)
        elapsed = time_grid_backward(
            lambda: handle.aba(timing_leaves["q"], timing_leaves["qd"], timing_leaves["u"]),
            args.warmup, args.iterations, torch,
        )
        results_out.record(model_name, "GRiD-torch", "backward", precision, robots,
                      handle.num_joints, handle.num_vel, "ABA", elapsed)
        check_leaves = grid_backward_leaves(articulus, articulus_model, robots, dtype,
                                             args.seed, perm, torch)
        grid_backward_once(
            lambda: handle.aba(check_leaves["q"], check_leaves["qd"], check_leaves["u"])
        )
        results[robots]["ABA"] = {
            "u_grad": check_leaves["u"].grad.detach().cpu().numpy().copy(),
            "qd_grad": check_leaves["qd"].grad.detach().cpu().numpy().copy(),
        }

        timing_leaves = grid_backward_leaves(articulus, articulus_model, robots, dtype,
                                              args.seed, perm, torch)
        elapsed = time_grid_backward(
            lambda: handle.inverse_dynamics(timing_leaves["q"], timing_leaves["qd"],
                                             qdd=timing_leaves["qdd"]),
            args.warmup, args.iterations, torch,
        )
        results_out.record(model_name, "GRiD-torch", "backward", precision, robots,
                      handle.num_joints, handle.num_vel, "RNEA", elapsed)
        check_leaves = grid_backward_leaves(articulus, articulus_model, robots, dtype,
                                             args.seed, perm, torch)
        grid_backward_once(
            lambda: handle.inverse_dynamics(check_leaves["q"], check_leaves["qd"],
                                             qdd=check_leaves["qdd"])
        )
        results[robots]["RNEA"] = {
            "qd_grad": check_leaves["qd"].grad.detach().cpu().numpy().copy(),
        }
    return results, perm


# ---- cross-check -------------------------------------------------------------


def compare_gradient(model_name: str, backend: str, precision: str, robots: int,
                      operation: str, field: str, grid_grad: np.ndarray | None,
                      articulus_grad: np.ndarray, perm: np.ndarray) -> None:
    """articulus_grad is (nv, B); grid_grad is (B, nv) in GRiD's tangent order. Both are
    tangent-space (nv-wide) cotangents, so GRiD's tangent order (``perm``) is the only
    conversion needed (no quaternion pullback, unlike the q cotangent -- see module docstring)."""
    actual = np.ascontiguousarray(np.asarray(articulus_grad).T)[:, perm]
    actual_checksum = checksum(actual)
    if grid_grad is None:
        print(
            "CHECK "
            f"model={model_name} backend={backend} precision={precision} robots={robots} "
            f"operation={operation} field={field} checksum={actual_checksum:.9g}"
        )
        return
    expected = np.asarray(grid_grad)
    difference = float(np.max(np.abs(expected.astype(np.float64) - actual.astype(np.float64))))
    if precision == "float":
        matches = np.allclose(expected, actual, rtol=2.0e-3, atol=2.0e-2)
    else:
        matches = np.allclose(expected, actual, rtol=1.0e-7, atol=1.0e-8)
    status = "ok" if matches else "mismatch"
    print(
        "CHECK "
        f"model={model_name} backend={backend} precision={precision} robots={robots} "
        f"operation={operation} field={field} grid_checksum={checksum(expected):.9g} "
        f"articulus_checksum={actual_checksum:.9g} max_abs_diff={difference:.9g} status={status}"
    )
    if not matches:
        raise RuntimeError(
            f"{model_name} {operation} {field}: GRiD and Articulus gradients differ "
            f"(max_abs_diff={difference:g})"
        )


# ---- Articulus side ----------------------------------------------------------


def run_articulus_simd_vjp(args, results_out: Results, articulus, model_name: str, precision: str,
                            threads: int, grid_results: dict[int, dict[str, dict]] | None,
                            grid_perm: np.ndarray | None) -> None:
    dtype = precision_dtype(precision)
    model = load_model(articulus, model_name, precision, floating_base=True)
    workspace_type = (
        articulus.batch.BatchWorkspace if precision == "double" else articulus.batch.BatchWorkspace32
    )
    perm = floating_swap(model.nv) if grid_perm is None else grid_perm
    backend_label = f"Articulus-SIMD-t{threads}"
    for robots in args.robots:
        states = make_states(articulus, model, robots, dtype, args.seed, perm)
        workspace = workspace_type(model, robots, threads=threads)
        # The all-ones cotangent matches GRiD-torch's `out.sum()` loss (whose cotangent on the
        # output is also all ones), so the two backends are differentiating the same scalar.
        ones = np.ones((model.nv, robots), dtype=dtype)

        elapsed = time_operation(
            lambda: articulus.batch.aba_vjp(workspace, states.q_art, states.v_art,
                                             states.tau_art, ones),
            args.warmup, args.iterations,
        )
        results_out.record(model_name, backend_label, "backward", precision, robots,
                      model.nq, model.nv, "ABA", elapsed)
        _, tau_bar, _, v_bar = articulus.batch.aba_vjp(
            workspace, states.q_art, states.v_art, states.tau_art, ones
        )
        grid = None if grid_results is None else grid_results[robots]["ABA"]
        compare_gradient(model_name, backend_label, precision, robots, "ABA", "tau_bar/u",
                          None if grid is None else grid["u_grad"], tau_bar, perm)
        compare_gradient(model_name, backend_label, precision, robots, "ABA", "v_bar/qd",
                          None if grid is None else grid["qd_grad"], v_bar, perm)

        elapsed = time_operation(
            lambda: articulus.batch.rnea_vjp(workspace, states.q_art, states.v_art,
                                              states.a_art, ones),
            args.warmup, args.iterations,
        )
        results_out.record(model_name, backend_label, "backward", precision, robots,
                      model.nq, model.nv, "RNEA", elapsed)
        _, _, v_bar, _ = articulus.batch.rnea_vjp(
            workspace, states.q_art, states.v_art, states.a_art, ones
        )
        grid = None if grid_results is None else grid_results[robots]["RNEA"]
        compare_gradient(model_name, backend_label, precision, robots, "RNEA", "v_bar/qd",
                          None if grid is None else grid["qd_grad"], v_bar, perm)


def run_articulus_cuda_vjp(args, results_out: Results, articulus, model_name: str, precision: str,
                            grid_results: dict[int, dict[str, dict]] | None,
                            grid_perm: np.ndarray | None) -> None:
    if articulus.cuda is None or not articulus.cuda.is_available():
        return
    dtype = precision_dtype(precision)
    model = load_model(articulus, model_name, precision, floating_base=True)
    device_model_type = (
        articulus.cuda.DeviceModel if precision == "double" else articulus.cuda.DeviceModel32
    )
    batch_type = articulus.cuda.Batch if precision == "double" else articulus.cuda.Batch32
    perm = floating_swap(model.nv) if grid_perm is None else grid_perm
    for robots in args.robots:
        states = make_states(articulus, model, robots, dtype, args.seed, perm)
        ones = np.ones((model.nv, robots), dtype=dtype)
        device_model = device_model_type(model)
        batch = batch_type(device_model, model, robots)
        batch.upload(q=states.q_art, v=states.v_art, a=states.a_art, tau=states.tau_art)
        batch.upload_cotangents(a_bar=ones, tau_bar=ones)
        articulus.cuda.synchronize()

        for mode, download in (("compute", False), ("end-to-end", True)):
            elapsed = time_operation(
                lambda: articulus.cuda.aba_vjp(batch, download=download),
                args.warmup, args.iterations, articulus.cuda.synchronize,
            )
            results_out.record(model_name, "Articulus-CUDA", mode, precision, robots,
                         model.nq, model.nv, "ABA", elapsed)
        _, tau_bar, _, v_bar = articulus.cuda.aba_vjp(batch, download=True)
        grid = None if grid_results is None else grid_results[robots]["ABA"]
        compare_gradient(model_name, "Articulus-CUDA", precision, robots, "ABA", "tau_bar/u",
                          None if grid is None else grid["u_grad"], tau_bar, perm)
        compare_gradient(model_name, "Articulus-CUDA", precision, robots, "ABA", "v_bar/qd",
                          None if grid is None else grid["qd_grad"], v_bar, perm)

        # aba_vjp overwrites the batch's acceleration buffer (same storage rnea_vjp reads as its
        # primal "a" input) the same way plain aba() does -- restore it before timing RNEA so
        # operation order cannot affect either timing or checks.
        batch.upload(a=states.a_art)
        articulus.cuda.synchronize()

        for mode, download in (("compute", False), ("end-to-end", True)):
            elapsed = time_operation(
                lambda: articulus.cuda.rnea_vjp(batch, download=download),
                args.warmup, args.iterations, articulus.cuda.synchronize,
            )
            results_out.record(model_name, "Articulus-CUDA", mode, precision, robots,
                         model.nq, model.nv, "RNEA", elapsed)
        _, _, v_bar, _ = articulus.cuda.rnea_vjp(batch, download=True)
        grid = None if grid_results is None else grid_results[robots]["RNEA"]
        compare_gradient(model_name, "Articulus-CUDA", precision, robots, "RNEA", "v_bar/qd",
                          None if grid is None else grid["qd_grad"], v_bar, perm)


def main() -> None:
    args = parse_args()
    check_options(args, "simd_threads")
    grid_rbd, articulus = require_imports()
    results_out = Results("grid_backward", args.csv)

    backends = ("grid", "cuda", "simd") if args.backend == "all" else (args.backend,)
    for model_name in args.models:
        for precision in requested_precisions(args.precision):
            articulus_model = load_model(articulus, model_name, "double", floating_base=True)
            grid_results, grid_perm = None, None
            if "grid" in backends:
                grid_results, grid_perm = run_grid_torch(
                    args, results_out, grid_rbd, articulus, model_name, precision, articulus_model
                )
                # GRiD-torch's retained autograd graphs leave PyTorch's caching allocator
                # holding most of the device; give it back before Articulus allocates.
                gc.collect()
                require_torch().cuda.empty_cache()
            if "cuda" in backends:
                run_articulus_cuda_vjp(args, results_out, articulus, model_name, precision,
                                       grid_results, grid_perm)
            if "simd" in backends:
                for threads in args.simd_threads:
                    run_articulus_simd_vjp(
                        args, results_out, articulus, model_name, precision, threads,
                        grid_results, grid_perm,
                    )


if __name__ == "__main__":
    main()
