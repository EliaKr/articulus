#!/usr/bin/env python3
"""Compare GRiD with Articulus on batched Go2 and G1 dynamics kernels (CUDA only).

GRiD (https://github.com/A2R-Lab/GRiD) turns a URDF into per-robot CUDA kernels via its own
code generator. This script feeds Articulus's own Go2/G1 URDF assets into GRiD's
``register_robot`` -- not GRiD's bundled copies -- so both libraries load byte-identical
models, then times RNEA, ABA, CRBA and Minv: the one-for-one subset GRiD's numpy handle
exposes. There is no Jacobian row: GRiD's analogue (``end_effector_pose_gradient``) is
end-effector-specific, not an arbitrary-frame ``frame_jacobian`` like Articulus/Bard's, so it
is intentionally excluded here, the same way the Bard comparison documents its own exclusions
(see ``bard_benchmark.py`` and the "Important comparison details" section of
``docs/benchmarks/cross-library.md``).

Model registration (URDF parsing, CUDA codegen, nvcc compile, caching under
``~/.cache/grid-rbd/``) happens once per (model, precision), before any timed region --
mirroring ``bard_benchmark.py``'s own ``build_model_from_urdf`` discipline. The timed region
for each operation is exactly one call; no array conversion happens inside it.

GRiD's numpy handle takes host arrays and always returns a host array (there is no
device-resident/no-download mode on this backend, unlike Articulus's CUDA path), so every GRiD
timing here is inherently end-to-end: upload, compute and download in every call. Articulus is
therefore timed and printed in *both* modes -- "compute" (inputs uploaded once before timing,
``download=False``) and "end-to-end" (the operation's inputs uploaded from host arrays and the
result downloaded in every timed call, ``download=True``) -- but only the end-to-end row is the
fair comparison against GRiD; the compute row is for context, same spirit as the "C / E" pairs
in ``docs/benchmarks/cross-library.md``.

Only use Go2 and G1 (the two robots common to Articulus's assets, GRiD's shipped config, and
the existing Bard comparison), and only ``algorithm_list=["inverse_dynamics", "aba", "crba",
"minv"]`` -- GRiD's *default* registration also builds every second-order-derivative/Hessian/
MuJoCo-convention kernel, which is unnecessary here and, for a floating base, can take many
minutes to compile (not a hang; see GRiD's own ``docs/agent_debugging_guide.md`` on
distinguishing a slow ``cicc``/``ptxas`` compile from an actual hang). Restricting
``algorithm_list`` to what this script needs cuts Go2 registration from an unbounded multi-
minute compile to about 20 seconds.

Conventions. GRiD/Pinocchio and Articulus disagree on two floating-base layouts; this script
converts between them outside every timed region, derived empirically against this script's
own gravity-only and random-state checks (not assumed from documentation):

  * ``q``: Articulus is ``[qw, qx, qy, qz, px, py, pz, joints...]``; GRiD/Pinocchio is
    ``[px, py, pz, qx, qy, qz, qw, joints...]`` (position first, quaternion xyzw).
  * ``v``/``a``/``tau`` (and the first 6 rows/columns of ``M``/``Minv``): Articulus's floating
    block is ``[angular; linear]``; GRiD/Pinocchio's is ``[linear; angular]``. The joints
    (index 6 onward, and ``q`` from index 7) are matched by name (``grid_permutation``): GRiD
    keeps the URDF's joint order, which is Articulus's for Go2 and G1 but not for Talos.

Install GRiD separately (it is not vendored into Articulus's build):

    git clone --recurse-submodules https://github.com/A2R-Lab/GRiD
    cd GRiD && bash install/base_install.sh      # creates GRiD/.venv with grid_rbd installed

Typical use (GRiD's own venv python, with Articulus's build on PYTHONPATH):

    PYTHONPATH=build-python/python /path/to/GRiD/.venv/bin/python3 \\
        scripts/benchmarks/grid_benchmark.py --precision float --robots 16 64 1024
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np

from common import (URDFS, Results, add_common_arguments, check_options, compare_outputs,
                    import_articulus, load_model, precision_dtype, random_states,
                    requested_precisions, time_operation)

MODELS = ("go2", "g1")
OPERATIONS = ("RNEA", "ABA", "CRBA", "Minv")
ALGORITHM_LIST = ["inverse_dynamics", "aba", "crba", "minv"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Time GRiD and Articulus CUDA RNEA/ABA/CRBA/Minv on Go2 and G1."
    )
    add_common_arguments(parser, MODELS, [1, 16, 32, 64, 128, 256, 1024, 2048, 4096], 50, 200)
    parser.add_argument(
        "--backend", choices=("grid", "cuda", "simd", "all"), default="all",
        help="'cuda' and 'simd' both mean Articulus; 'all' runs GRiD + both Articulus backends",
    )
    parser.add_argument(
        "--simd-threads",
        nargs="+",
        type=int,
        default=[1],
        help="Articulus SIMD worker thread counts to report, one column each (0 = hardware "
        "concurrency)",
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="ignore GRiD's .so cache and recompile (e.g. after editing GRiD itself)",
    )
    return parser.parse_args()


def require_imports():
    try:
        import grid_rbd
    except ImportError as error:  # pragma: no cover - depends on the benchmark environment
        raise SystemExit(
            "grid_rbd is not installed; see this script's module docstring for GRiD's install "
            "steps (https://github.com/A2R-Lab/GRiD)"
        ) from error
    return grid_rbd, import_articulus()


def floating_swap(nv: int) -> np.ndarray:
    """Permutation swapping Articulus's floating-base [angular; linear] tangent block for
    GRiD/Pinocchio's [linear; angular] one, with the joints in the same order on both sides."""
    return np.array([3, 4, 5, 0, 1, 2] + list(range(6, nv)))


def grid_permutation(model, handle) -> np.ndarray:
    """GRiD's tangent order as indices into Articulus's (``grid_v = articulus_v[perm]``): the
    floating block swapped, then each GRiD joint at its Articulus coordinate, matched by name.
    Every joint after the floating base must have one coordinate."""
    articulus_index = {
        model.joint_name(body): model.v_index[body]
        for body in range(1, model.num_bodies)
        if model.v_index[body] >= 6
    }
    perm = floating_swap(model.nv)
    for joint in handle.model_descriptor["joints"]:
        if joint["kind"] == "floating" or not joint["owns_coordinates"]:
            continue
        if joint["local_nv"] != 1 or joint["local_nq"] != 1:
            raise RuntimeError(f"GRiD joint {joint['name']} has more than one coordinate")
        if joint["name"] not in articulus_index:
            raise RuntimeError(f"GRiD joint {joint['name']} is not an Articulus joint")
        perm[joint["v_start"]] = articulus_index[joint["name"]]
    if sorted(perm) != list(range(model.nv)):
        raise RuntimeError("GRiD's joints do not cover Articulus's coordinates")
    return perm


def articulus_q_to_grid(q: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """[qw, qx, qy, qz, px, py, pz, joints...] -> [px, py, pz, qx, qy, qz, qw, joints...], the
    joints in GRiD's order (``perm`` from ``grid_permutation``)."""
    out = np.empty_like(q)
    out[..., 0:3] = q[..., 4:7]
    out[..., 3:6] = q[..., 1:4]
    out[..., 6] = q[..., 0]
    out[..., 7:] = q[..., perm[6:] + 1]
    return out


@dataclass(frozen=True)
class States:
    """Both layouts are prepared once, before any timed operation."""

    q_art: np.ndarray  # (B, nq) batch-first, Articulus q layout
    v_art: np.ndarray  # (B, nv)
    a_art: np.ndarray  # (B, nv)
    tau_art: np.ndarray  # (B, nv)
    q_grid: np.ndarray  # (B, nq) batch-first, GRiD q layout
    qd_grid: np.ndarray  # (B, nv) batch-first, GRiD v layout
    qdd_grid: np.ndarray  # (B, nv)
    tau_grid: np.ndarray  # (B, nv)


def make_states(
    articulus, model, robots: int, dtype: np.dtype, seed: int, perm: np.ndarray
) -> States:
    q, v, a, tau = random_states(articulus, model, robots, seed)
    q_grid = articulus_q_to_grid(q, perm).astype(dtype, copy=False)
    qd_grid = v[:, perm].astype(dtype, copy=False)
    qdd_grid = a[:, perm].astype(dtype, copy=False)
    tau_grid = tau[:, perm].astype(dtype, copy=False)

    return States(
        np.ascontiguousarray(q.astype(dtype, copy=False)),
        np.ascontiguousarray(v.astype(dtype, copy=False)),
        np.ascontiguousarray(a.astype(dtype, copy=False)),
        np.ascontiguousarray(tau.astype(dtype, copy=False)),
        np.ascontiguousarray(q_grid),
        np.ascontiguousarray(qd_grid),
        np.ascontiguousarray(qdd_grid),
        np.ascontiguousarray(tau_grid),
    )


def grid_output_to_articulus(operation: str, output: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Convert GRiD's result to Articulus's coordinate order (both are batch-first): undo
    ``perm``."""
    inverse = np.argsort(perm)
    if operation in ("RNEA", "ABA"):
        return output[:, inverse]
    if operation in ("CRBA", "Minv"):
        return output[:, inverse][:, :, inverse]
    raise ValueError(f"unknown operation: {operation}")


def check(model_name: str, backend: str, precision: str, robots: int, operation: str,
          grid_result: np.ndarray | None, articulus_result) -> None:
    compare_outputs(
        f"model={model_name} backend={backend} precision={precision} robots={robots} "
        f"operation={operation}", "GRiD", grid_result, articulus_result, precision)


def run_grid(
    args,
    results_out: Results,
    grid_rbd,
    articulus,
    model_name: str,
    precision: str,
    articulus_model,
) -> dict[int, dict[str, np.ndarray]]:
    dtype = precision_dtype(precision)
    handle = grid_rbd.register_robot(
        name=f"{model_name}_articulus_bench",
        urdf_path=str(URDFS[model_name]),
        floating_base=True,
        max_batch_size=max(args.robots),
        dtype="float32" if precision == "float" else "float64",
        algorithm_list=ALGORITHM_LIST,
        force_rebuild=args.force_rebuild,
    )
    if handle.num_joints != articulus_model.nq or handle.num_vel != articulus_model.nv:
        raise RuntimeError(
            f"{model_name}: GRiD dimensions ({handle.num_joints}, {handle.num_vel}) differ "
            f"from Articulus ({articulus_model.nq}, {articulus_model.nv})"
        )
    perm = grid_permutation(articulus_model, handle)
    results: dict[int, dict[str, np.ndarray]] = {}
    for robots in args.robots:
        states = make_states(articulus, articulus_model, robots, dtype, args.seed, perm)
        operations = {
            "RNEA": lambda: handle.inverse_dynamics(
                states.q_grid, states.qd_grid, states.qdd_grid
            ),
            "ABA": lambda: handle.aba(states.q_grid, states.qd_grid, states.tau_grid),
            "CRBA": lambda: handle.crba(states.q_grid),
            "Minv": lambda: handle.minv(states.q_grid),
        }
        results[robots] = {}
        for operation in OPERATIONS:
            elapsed = time_operation(operations[operation], args.warmup, args.iterations)
            results_out.record(model_name, "GRiD", "end-to-end", precision, robots,
                               handle.num_joints, handle.num_vel, operation, elapsed)
            results[robots][operation] = grid_output_to_articulus(
                operation, operations[operation](), perm
            )
    return results


def run_articulus_cuda(
    args,
    results_out: Results,
    articulus,
    model_name: str,
    precision: str,
    grid_results: dict[int, dict[str, np.ndarray]] | None,
) -> None:
    if articulus.cuda is None or not articulus.cuda.is_available():
        return
    dtype = precision_dtype(precision)
    model = load_model(articulus, model_name, precision, floating_base=True)
    device_model_type = (
        articulus.cuda.DeviceModel if precision == "double" else articulus.cuda.DeviceModel32
    )
    batch_type = articulus.cuda.Batch if precision == "double" else articulus.cuda.Batch32
    perm = floating_swap(model.nv)
    for robots in args.robots:
        states = make_states(articulus, model, robots, dtype, args.seed, perm)
        device_model = device_model_type(model)
        batch = batch_type(device_model, model, robots)
        batch.upload(q=states.q_art, v=states.v_art, a=states.a_art, tau=states.tau_art)
        articulus.cuda.synchronize()
        operations = {
            "RNEA": lambda download: articulus.cuda.rnea(batch, download=download),
            "ABA": lambda download: articulus.cuda.aba(batch, download=download),
            "CRBA": lambda download: articulus.cuda.crba(batch, download=download),
            "Minv": lambda download: articulus.cuda.inverse_mass_matrix(batch, download=download),
        }
        # The host inputs each operation reads, uploaded inside the end-to-end timing as GRiD's
        # numpy handle uploads its own.
        inputs = {
            "RNEA": {"q": states.q_art, "v": states.v_art, "a": states.a_art},
            "ABA": {"q": states.q_art, "v": states.v_art, "tau": states.tau_art},
            "CRBA": {"q": states.q_art},
            "Minv": {"q": states.q_art},
        }

        def end_to_end(operation: str):
            batch.upload(**inputs[operation])
            return operations[operation](True)

        for operation in OPERATIONS:
            if operation == "ABA":
                # RNEA writes its torque result into the CUDA batch. Restore the independent
                # ABA input before timing so operation order cannot affect either timing or
                # checks.
                batch.upload(tau=states.tau_art)
                articulus.cuda.synchronize()
            for mode, download in (("compute", False), ("end-to-end", True)):
                elapsed = time_operation(
                    (lambda: end_to_end(operation)) if download
                    else (lambda: operations[operation](False)),
                    args.warmup,
                    args.iterations,
                    articulus.cuda.synchronize,
                )
                results_out.record(model_name, "Articulus-CUDA", mode, precision, robots,
                                   model.nq, model.nv, operation, elapsed)
            if operation == "ABA":
                batch.upload(tau=states.tau_art)
                articulus.cuda.synchronize()
            result = end_to_end(operation)
            check(
                model_name,
                "Articulus-CUDA",
                precision,
                robots,
                operation,
                None if grid_results is None else grid_results[robots][operation],
                result,
            )


def run_articulus_simd(
    args,
    results_out: Results,
    articulus,
    model_name: str,
    precision: str,
    threads: int,
    grid_results: dict[int, dict[str, np.ndarray]] | None,
) -> None:
    dtype = precision_dtype(precision)
    model = load_model(articulus, model_name, precision, floating_base=True)
    workspace_type = (
        articulus.batch.BatchWorkspace
        if precision == "double"
        else articulus.batch.BatchWorkspace32
    )
    perm = floating_swap(model.nv)
    backend_label = f"Articulus-SIMD-t{threads}"
    for robots in args.robots:
        states = make_states(articulus, model, robots, dtype, args.seed, perm)
        workspace = workspace_type(model, robots, threads=threads)
        operations = {
            "RNEA": lambda: articulus.batch.rnea(
                workspace, states.q_art, states.v_art, states.a_art
            ),
            "ABA": lambda: articulus.batch.aba(
                workspace, states.q_art, states.v_art, states.tau_art
            ),
            "CRBA": lambda: articulus.batch.crba(workspace, states.q_art),
            "Minv": lambda: articulus.batch.inverse_mass_matrix(workspace, states.q_art),
        }
        for operation in OPERATIONS:
            elapsed = time_operation(operations[operation], args.warmup, args.iterations)
            results_out.record(model_name, backend_label, "end-to-end", precision, robots,
                               model.nq, model.nv, operation, elapsed)
            result = operations[operation]()
            check(
                model_name,
                backend_label,
                precision,
                robots,
                operation,
                None if grid_results is None else grid_results[robots][operation],
                result,
            )


def main() -> None:
    args = parse_args()
    check_options(args, "simd_threads")
    grid_rbd, articulus = require_imports()
    results_out = Results("grid", args.csv)
    if not articulus.cuda.is_available():
        raise SystemExit("Articulus has no CUDA device available")

    backends = ("grid", "cuda", "simd") if args.backend == "all" else (args.backend,)
    for model_name in args.models:
        for precision in requested_precisions(args.precision):
            articulus_model = load_model(articulus, model_name, "double", floating_base=True)
            grid_results = None
            if "grid" in backends:
                grid_results = run_grid(
                    args, results_out, grid_rbd, articulus, model_name, precision,
                    articulus_model
                )
            if "cuda" in backends:
                run_articulus_cuda(args, results_out, articulus, model_name, precision,
                                   grid_results)
            if "simd" in backends:
                for threads in args.simd_threads:
                    run_articulus_simd(
                        args, results_out, articulus, model_name, precision, threads,
                        grid_results
                    )


if __name__ == "__main__":
    main()
