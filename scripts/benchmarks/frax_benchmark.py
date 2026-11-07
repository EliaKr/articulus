#!/usr/bin/env python3
"""Compare frax with Articulus on batched G1 and Go2 dynamics and their VJPs.

frax (https://github.com/StanfordASL/frax) is written in JAX: every frax row is one call of a
``jax.jit(jax.vmap(...))`` of a frax method, compiled during the warmup and timed until its
result is ready. Its forward dynamics is CRBA plus a dense SPD solve rather than ABA, and its
VJPs come from ``jax.vjp`` (reverse-mode autodiff through the primal), against Articulus's
analytical ``aba_vjp``/``rnea_vjp``. Both VJPs also return the primal, and use an all-ones
cotangent. Inputs are placed on the device before timing, and no timed region downloads.

Typical use::

    PYTHONPATH=build-prebuilt-pinocchio/python \
        python3 scripts/benchmarks/frax_benchmark.py --precision both --device both

Install frax (and a CUDA-enabled JAX for the GPU rows) separately, as described by its upstream
project: https://github.com/StanfordASL/frax
"""

from __future__ import annotations

import argparse
import os

# Set before JAX is imported. frax's recommended single-threaded CPU configuration (the
# comparison is against one Articulus SIMD thread), and no up-front reservation of most of
# the GPU, which the Articulus CUDA rows of the same process also need. Values already in the
# environment are kept.
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false "
                      "--xla_cpu_scheduler_type=CPU_SCHEDULER_TYPE_MEMORY_OPTIMIZED")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np

from common import (URDFS, Results, add_common_arguments, check_options, compare_outputs,
                    import_articulus, load_model, precision_dtype, random_states,
                    requested_precisions, time_operation)

# frax does not support the mimic joints of the Panda and Talos assets.
MODELS = ("g1", "go2")
OPERATIONS = ("RNEA", "ABA", "CRBA", "ABA-VJP", "RNEA-VJP")
# frax's spatial base acceleration that applies gravity (it is fixed inside forward_dynamics).
GRAVITY = (0.0, 0.0, 9.81, 0.0, 0.0, 0.0)
# (rtol, atol as a fraction of the output's largest entry). G1's accelerations reach 1e4 and
# its mass matrix is poorly conditioned, so an absolute tolerance must scale with the output;
# the VJPs sum many terms of either sign (an all-ones cotangent) and get a looser one.
TOLERANCES = {"float": (2.0e-4, 1.0e-4), "double": (1.0e-8, 1.0e-10)}
VJP_TOLERANCES = {"float": (2.0e-3, 1.0e-3), "double": (1.0e-8, 1.0e-9)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Time frax and Articulus batched RNEA/ABA/CRBA kernels and their VJPs."
    )
    add_common_arguments(parser, MODELS, [1, 16, 32, 64, 128, 256, 1024, 2048, 4096], 50, 200)
    parser.add_argument("--backend", choices=("frax", "articulus", "all"), default="all")
    parser.add_argument("--device", choices=("cpu", "cuda", "both"), default="both")
    parser.add_argument(
        "--threads", type=int, default=1, help="Articulus SIMD threads (0 = hardware concurrency)"
    )
    parser.add_argument(
        "--floating-base", action="store_true",
        help="build both models with a floating base (frax's quaternion base)"
    )
    return parser.parse_args()


def require_imports():
    try:
        import jax
        import frax
    except ImportError as error:  # pragma: no cover - depends on the benchmark environment
        raise SystemExit(
            "frax is not installed; install it from https://github.com/StanfordASL/frax"
        ) from error
    return jax, frax, import_articulus()


def jax_device(jax, device: str):
    try:
        return jax.devices("gpu" if device == "cuda" else "cpu")[0]
    except RuntimeError:
        return None


# ---- coordinates --------------------------------------------------------------------------
#
# Every robot starts at the neutral configuration (identity base orientation), where the two
# floating-base conventions differ only in their layouts and in the base acceleration:
#   q:   Articulus [qw qx qy qz, px py pz, joints], frax [px py pz, qw qx qy qz, joints];
#   v:   Articulus [angular; linear] (body), frax [linear; angular] with the linear part the
#        world velocity of the base origin (equal to the body one at identity orientation);
#   a:   frax's linear base acceleration is the classical one, linear + angular x linear;
#   tau: the same reordering as v. M permutes its rows and columns the same way.
# With a fixed base all of these are the identity.


def base_swap(x, xp):
    """Swaps the first two 3-blocks (Articulus [angular; linear] <-> frax [linear; angular])."""
    return xp.concatenate([x[3:6], x[0:3], x[6:]])


def frax_q(q, xp):
    return xp.concatenate([q[4:7], q[0:4], q[7:]])


def frax_acceleration(a, v, xp):
    """Articulus base acceleration -> frax's: the spatial one plus angular x linear."""
    linear = a[3:6] + xp.cross(v[0:3], v[3:6])
    return xp.concatenate([linear, a[0:3], a[6:]])


def articulus_acceleration(a, v, xp):
    """frax base acceleration -> Articulus's, given v in Articulus's layout."""
    linear = a[0:3] - xp.cross(v[0:3], v[3:6])
    return xp.concatenate([a[3:6], linear, a[6:]])


def frax_functions(jax, robot, floating: bool):
    """Per-robot frax functions: `timed` in frax's own coordinates, and `checked`, the same
    quantities in Articulus's coordinates and output order, for the untimed comparisons."""
    jnp = jax.numpy

    def gravity():
        # Built at trace time so it takes the precision of the run (x64 on or off).
        return jnp.array(GRAVITY)

    def rnea(q, v, a):
        return robot.rnea(q, v, a, gravity(), None)

    def forward(q, v, tau):
        return robot.forward_dynamics(q, v, tau, None)

    def aba_vjp(q, v, tau, a_bar):
        a, pullback = jax.vjp(forward, q, v, tau)
        return (a, *pullback(a_bar))

    def rnea_vjp(q, v, a, tau_bar):
        tau, pullback = jax.vjp(rnea, q, v, a)
        return (tau, *pullback(tau_bar))

    timed = {"RNEA": rnea, "ABA": forward, "CRBA": robot.crba, "ABA-VJP": aba_vjp,
             "RNEA-VJP": rnea_vjp}

    if not floating:
        def checked_aba_vjp(q, v, tau, a_bar):
            a, q_bar, v_bar, tau_bar = aba_vjp(q, v, tau, a_bar)
            return jnp.concatenate([a, tau_bar, q_bar, v_bar])

        def checked_rnea_vjp(q, v, a, tau_bar):
            tau, q_bar, v_bar, a_bar = rnea_vjp(q, v, a, tau_bar)
            return jnp.concatenate([tau, q_bar, v_bar, a_bar])

        checked = dict(timed, **{"ABA-VJP": checked_aba_vjp, "RNEA-VJP": checked_rnea_vjp})
        return timed, checked

    def rnea_articulus(q, v, a):
        return base_swap(rnea(frax_q(q, jnp), base_swap(v, jnp), frax_acceleration(a, v, jnp)), jnp)

    def forward_articulus(q, v, tau):
        a = forward(frax_q(q, jnp), base_swap(v, jnp), base_swap(tau, jnp))
        return articulus_acceleration(a, v, jnp)

    def crba_articulus(q):
        M = robot.crba(frax_q(q, jnp))
        order = jnp.array([3, 4, 5, 0, 1, 2, *range(6, M.shape[0])])
        return M[order][:, order]

    # The configuration cotangents are left out: Articulus's is a tangent vector (nv) and
    # frax's is taken through the quaternion's four coordinates (nq).
    def checked_aba_vjp(q, v, tau, a_bar):
        a, pullback = jax.vjp(lambda v_, tau_: forward_articulus(q, v_, tau_), v, tau)
        v_bar, tau_bar = pullback(a_bar)
        return jnp.concatenate([a, tau_bar, v_bar])

    def checked_rnea_vjp(q, v, a, tau_bar):
        tau, pullback = jax.vjp(lambda v_, a_: rnea_articulus(q, v_, a_), v, a)
        v_bar, a_bar = pullback(tau_bar)
        return jnp.concatenate([tau, v_bar, a_bar])

    checked = {"RNEA": rnea_articulus, "ABA": forward_articulus, "CRBA": crba_articulus,
               "ABA-VJP": checked_aba_vjp, "RNEA-VJP": checked_rnea_vjp}
    return timed, checked


def operation_inputs(operation: str, q, v, a, tau, ones):
    return {"RNEA": (q, v, a), "ABA": (q, v, tau), "CRBA": (q,), "ABA-VJP": (q, v, tau, ones),
            "RNEA-VJP": (q, v, a, ones)}[operation]


def batch_last(result) -> np.ndarray:
    """frax's batch-first result -> Articulus's batch-last layout."""
    result = np.asarray(result)
    return np.moveaxis(result, 0, -1)


def tolerances(operation: str, precision: str, expected) -> dict[str, tuple[float, float]]:
    rtol, fraction = (VJP_TOLERANCES if operation.endswith("VJP") else TOLERANCES)[precision]
    scale = max(1.0, float(np.max(np.abs(expected)))) if expected is not None else 1.0
    return {precision: (rtol, fraction * scale)}


def articulus_vjp_result(operation: str, outputs, floating: bool) -> np.ndarray:
    """Articulus's VJP outputs stacked in the order of frax_functions' `checked` VJPs."""
    if operation == "ABA-VJP":
        a, tau_bar, q_bar, v_bar = outputs
        parts = [a, tau_bar, v_bar] if floating else [a, tau_bar, q_bar, v_bar]
    else:
        tau, q_bar, v_bar, a_bar = outputs
        parts = [tau, v_bar, a_bar] if floating else [tau, q_bar, v_bar, a_bar]
    return np.concatenate([np.asarray(part) for part in parts])


# ---- frax side ----------------------------------------------------------------------------


def run_frax(args, results_out: Results, jax, frax, articulus, model_name: str, precision: str,
             device: str) -> dict[int, dict[str, np.ndarray]]:
    # x64 decides the precision of every array frax builds internally; with it off, frax's
    # float64 NumPy model data is converted to float32 as well.
    jax.config.update("jax_enable_x64", precision == "double")
    np_dtype = precision_dtype(precision)
    articulus_model = load_model(articulus, model_name, "double", True, args.floating_base)
    # frax orders the joints breadth-first by default; give it Articulus's (depth-first) order.
    # A floating base is Articulus's first joint and frax's six virtual ones.
    first = 2 if args.floating_base else 1
    joints = [articulus_model.joint_name(body)
              for body in range(first, articulus_model.num_bodies)]
    robot = frax.Robot(str(URDFS[model_name]), joint_ordering=joints,
                       floating_base="quaternion" if args.floating_base else None)
    if robot.nq != articulus_model.nq or robot.nv != articulus_model.nv:
        raise RuntimeError(
            f"{model_name}: frax dimensions ({robot.nq}, {robot.nv}) differ from "
            f"Articulus ({articulus_model.nq}, {articulus_model.nv})"
        )
    target = jax_device(jax, device)
    timed, checked = frax_functions(jax, robot, args.floating_base)
    timed = {op: jax.jit(jax.vmap(fn)) for op, fn in timed.items()}
    checked = {op: jax.jit(jax.vmap(fn)) for op, fn in checked.items()}
    results = {}
    for robots in args.robots:
        q, v, a, tau = (x.astype(np_dtype) for x in random_states(articulus, articulus_model,
                                                                  robots, args.seed))
        ones = np.ones_like(v)
        if args.floating_base:
            jnp = jax.numpy
            convert = lambda f, *x: np.asarray(jax.vmap(lambda *y: f(*y, jnp))(*x))
            frax_inputs = (convert(frax_q, q), convert(base_swap, v),
                           convert(frax_acceleration, a, v), convert(base_swap, tau))
        else:
            frax_inputs = (q, v, a, tau)
        put = lambda x: jax.device_put(x, target)
        fq, fv, fa, ftau, fones = (put(x) for x in (*frax_inputs, ones))
        aq, av, aa, atau = (put(x) for x in (q, v, a, tau))
        results[robots] = {}
        for operation in OPERATIONS:
            function = timed[operation]
            inputs = operation_inputs(operation, fq, fv, fa, ftau, fones)
            # JAX dispatches asynchronously: the timed region ends when the last call's result
            # is ready, and calls on one device complete in order.
            last = [None]

            def call():
                last[0] = function(*inputs)

            elapsed = time_operation(call, args.warmup, args.iterations,
                                     lambda: jax.block_until_ready(last[0]))
            results_out.record(model_name, f"frax-{device.upper()}", "compute", precision,
                               robots, robot.nq, robot.nv, operation, elapsed)
            output = checked[operation](*operation_inputs(operation, aq, av, aa, atau, fones))
            if np.asarray(output).dtype != np_dtype:
                raise RuntimeError(f"{model_name} {operation}: frax returned "
                                   f"{np.asarray(output).dtype}, expected {np_dtype}")
            results[robots][operation] = batch_last(output)
    return results


# ---- Articulus side -----------------------------------------------------------------------


def check(model_name: str, backend: str, device: str, precision: str, robots: int,
          operation: str, frax_results, articulus_result) -> None:
    expected = None if frax_results is None else frax_results[robots][operation]
    compare_outputs(
        f"model={model_name} backend={backend} device={device} precision={precision} "
        f"robots={robots} operation={operation}",
        "frax", expected, articulus_result, precision,
        tolerances(operation, precision, expected))


def articulus_states(articulus, model, robots: int, precision: str, seed: int):
    """Batch-last (q, v, a, tau) and an all-ones cotangent, Articulus's SIMD/CUDA layout."""
    np_dtype = precision_dtype(precision)
    states = random_states(articulus, model, robots, seed)
    q, v, a, tau = (np.ascontiguousarray(x.T.astype(np_dtype)) for x in states)
    return q, v, a, tau, np.ones_like(v)


def run_articulus_simd(args, results_out: Results, articulus, model_name: str, precision: str,
                       frax_results) -> None:
    model = load_model(articulus, model_name, precision, True, args.floating_base)
    workspace_type = (
        articulus.batch.BatchWorkspace if precision == "double" else articulus.batch.BatchWorkspace32
    )
    batch = articulus.batch
    for robots in args.robots:
        q, v, a, tau, ones = articulus_states(articulus, model, robots, precision, args.seed)
        workspace = workspace_type(model, robots, threads=args.threads)
        operations = {
            "RNEA": lambda: batch.rnea(workspace, q, v, a),
            "ABA": lambda: batch.aba(workspace, q, v, tau),
            "CRBA": lambda: batch.crba(workspace, q),
            "ABA-VJP": lambda: batch.aba_vjp(workspace, q, v, tau, ones),
            "RNEA-VJP": lambda: batch.rnea_vjp(workspace, q, v, a, ones),
        }
        for operation in OPERATIONS:
            elapsed = time_operation(operations[operation], args.warmup, args.iterations)
            results_out.record(model_name, "Articulus-SIMD", "compute", precision, robots,
                               model.nq, model.nv, operation, elapsed)
            result = operations[operation]()
            if operation.endswith("VJP"):
                result = articulus_vjp_result(operation, result, args.floating_base)
            check(model_name, "Articulus-SIMD", "cpu", precision, robots, operation,
                  frax_results, result)


def run_articulus_cuda(args, results_out: Results, articulus, model_name: str, precision: str,
                       frax_results) -> None:
    if articulus.cuda is None or not articulus.cuda.is_available():
        return
    model = load_model(articulus, model_name, precision, True, args.floating_base)
    device_model_type = (
        articulus.cuda.DeviceModel if precision == "double" else articulus.cuda.DeviceModel32
    )
    batch_type = articulus.cuda.Batch if precision == "double" else articulus.cuda.Batch32
    cuda = articulus.cuda
    for robots in args.robots:
        q, v, a, tau, ones = articulus_states(articulus, model, robots, precision, args.seed)
        device_model = device_model_type(model)
        batch = batch_type(device_model, model, robots)
        # Upload once; no upload/download is performed by any timed operation.
        batch.upload(q=q, v=v, a=a, tau=tau)
        batch.upload_cotangents(a_bar=ones, tau_bar=ones)
        cuda.synchronize()
        operations = {
            "RNEA": cuda.rnea, "ABA": cuda.aba, "CRBA": cuda.crba,
            "ABA-VJP": cuda.aba_vjp, "RNEA-VJP": cuda.rnea_vjp,
        }
        for operation in OPERATIONS:
            # RNEA writes the batch's torques and ABA its accelerations, which the others read
            # as inputs: restore both around every operation, so that order affects neither the
            # timings nor the checks.
            batch.upload(a=a, tau=tau)
            cuda.synchronize()
            elapsed = time_operation(lambda: operations[operation](batch, download=False),
                                     args.warmup, args.iterations, cuda.synchronize)
            results_out.record(model_name, "Articulus-CUDA", "compute", precision, robots,
                               model.nq, model.nv, operation, elapsed)
            batch.upload(a=a, tau=tau)
            cuda.synchronize()
            result = operations[operation](batch)
            if operation.endswith("VJP"):
                result = articulus_vjp_result(operation, result, args.floating_base)
            check(model_name, "Articulus-CUDA", "cuda", precision, robots, operation,
                  frax_results, result)


def main() -> None:
    args = parse_args()
    check_options(args, "threads")
    jax, frax, articulus = require_imports()
    results_out = Results("frax", args.csv)

    devices = ("cpu", "cuda") if args.device == "both" else (args.device,)
    if "cuda" in devices and jax_device(jax, "cuda") is None:
        if args.device == "cuda":
            raise SystemExit("--device cuda requested but JAX has no GPU device")
        print("INFO JAX has no GPU device; skipping frax/Articulus CUDA rows")
        devices = ("cpu",)

    backends = ("frax", "articulus") if args.backend == "all" else (args.backend,)
    for model_name in args.models:
        for precision in requested_precisions(args.precision):
            for device in devices:
                frax_results = None
                if "frax" in backends:
                    frax_results = run_frax(args, results_out, jax, frax, articulus, model_name,
                                            precision, device)
                if "articulus" in backends:
                    run = run_articulus_simd if device == "cpu" else run_articulus_cuda
                    run(args, results_out, articulus, model_name, precision, frax_results)


if __name__ == "__main__":
    main()
