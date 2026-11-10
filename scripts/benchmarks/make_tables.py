#!/usr/bin/env python3
"""Turn raw benchmark repetitions into the tables of docs/benchmarks.md.

    scripts/benchmarks/make_tables.py --results bench-results \\
        --doc docs/benchmarks.md --csv docs/benchmarks_data.csv \\
        --tex docs/implementation/benchmark_teaser.tex

`--tex` also writes benchmark_figures.tex next to the teaser: LaTeX macros for the Pinocchio
figures quoted in the prose of the implementation guide. `--cross-library-tex PATH` turns the
cross-library tables of `--doc` into a LaTeX summary, with or without `--compare`.

`--results` is the directory written by run_benchmarks.sh (rep1/, rep2/, ..., each holding
the `--output csv` files of articulus_benchmarks and articulus_cuda_benchmarks). Every table
cell is the MEDIAN over the repetitions, in nanoseconds per robot. Host rows of a float run
are keyed as "<backend>-f32" (CUDA rows already name their precision). Tables in the document
live between marker comments, and only what is between them is rewritten:

    <!-- bench:begin TABLE_ID -->
    ...generated...
    <!-- bench:end TABLE_ID -->

The CSV holds n / min / p10 / p25 / median / p75 / p90 / max for every measured cell
(percentiles by linear interpolation), and a variability summary is generated too.

Before writing anything the checksums are cross-checked: within one repetition, every row
of an algorithm (same model, pose, precision and scenario) must report the same checksum on
every backend, to a relative tolerance (CHECKSUM_TOLERANCE). A mismatch means two backends
computed different things and is an error unless --allow-checksum-mismatch is given.
"""
import argparse
import collections
import csv
import glob
import math
import os
import re
import statistics
import sys

BACKENDS = ("CPU", "CPU-loop", "CPU-parallel", "SIMD", "Pinocchio", "CUDA-f64", "CUDA-f32",
            "CPU-f32", "CPU-loop-f32", "CPU-parallel-f32", "SIMD-f32")
NAMES = {"arm": "Arm", "a1": "A1", "g1": "G1", "go2": "Go2", "panda": "Panda", "talos": "Talos"}
# Relative checksum tolerance by (precision, rollout): a rollout amplifies rounding over its
# steps (see report_checksum_match in benchmarks/support/simulation.hpp).
CHECKSUM_TOLERANCE = {("double", False): 1e-6, ("double", True): 1e-4,
                      ("float", False): 5e-3, ("float", True): 5e-2}
ROWS = [("Arm", "neutral"), ("A1", "neutral"), ("G1", "neutral"), ("Go2", "neutral"),
        ("Go2", "standing"), ("Go2", "crouched"), ("Panda", "neutral"), ("Talos", "neutral")]
SIMULATION_ROWS = [("A1", "neutral"), ("G1", "neutral"), ("Go2", "neutral"),
                   ("Go2", "standing"), ("Go2", "crouched"), ("Panda", "neutral"),
                   ("Talos", "neutral")]
SIMULATION_SCENARIOS = ("fixed-gravity-comp", "fixed-pid-sine", "floating-gravity-comp")


# ---------------------------------------------------------------------------- parsing
def backend_key(row):
    backend = row["backend"]
    if row["precision"] == "float" and not backend.startswith("CUDA"):
        return backend + "-f32"
    return backend


def parse_results(results):
    """-> ({(model, pose, backend, algo, mode): [ns per robot, one per repetition]},
           num_reps, {backend: robot count used for that backend's rows},
           [checksum mismatches])"""
    data = collections.defaultdict(list)
    robot_counts = {}
    mismatches = []
    reps = sorted(glob.glob(os.path.join(results, "rep*")),
                  key=lambda p: int(re.sub(r"\D", "", os.path.basename(p)) or 0))
    if not reps:
        sys.exit(f"no rep*/ directories in {results}")
    for rep in reps:
        seen = {}
        checksums = collections.defaultdict(list)
        for path in sorted(glob.glob(os.path.join(rep, "*.csv"))):
            with open(path, newline="") as handle:
                for row in csv.DictReader(handle):
                    model = NAMES.get(row["model"])
                    if model is None:
                        continue
                    backend = backend_key(row)
                    robot_counts.setdefault(backend, int(row["robots"]))
                    seen[(model, row["pose"], backend, row["algorithm"], row["mode"])] = \
                        float(row["ns_per_robot"])
                    if row["checksum"]:
                        group = (model, row["pose"], row["precision"], row["scenario"],
                                 row["algorithm"])
                        checksums[group].append((backend, row["mode"], float(row["checksum"])))
        for key, value in seen.items():
            data[key].append(value)
        mismatches += check_checksums(os.path.basename(rep), checksums)
    return data, len(reps), robot_counts, mismatches


def check_checksums(rep, checksums):
    """Every row of one algorithm must report the same checksum on every backend."""
    mismatches = []
    for (model, pose, precision, scenario, algorithm), rows in checksums.items():
        tolerance = CHECKSUM_TOLERANCE[(precision, bool(scenario))]
        reference = rows[0]
        for backend, mode, value in rows[1:]:
            scale = max(1.0, abs(reference[2]), abs(value))
            if abs(value - reference[2]) > tolerance * scale:
                mismatches.append(
                    f"{rep}: {model} / {pose} {scenario} {precision} {algorithm}: "
                    f"{reference[0]} {reference[1]} = {reference[2]:.12g} but "
                    f"{backend} {mode} = {value:.12g}")
    return mismatches


def percentile(values, p):
    """Linear interpolation between order statistics (numpy's default method)."""
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    rank = (len(xs) - 1) * p / 100.0
    low, high = math.floor(rank), math.ceil(rank)
    return xs[low] + (xs[high] - xs[low]) * (rank - low)


def summarize(values):
    return {"n": len(values), "min": min(values), "p10": percentile(values, 10),
            "p25": percentile(values, 25), "median": statistics.median(values),
            "p75": percentile(values, 75), "p90": percentile(values, 90), "max": max(values)}


class Cells:
    def __init__(self, data):
        self.data = data
        self.stats = {k: summarize(v) for k, v in data.items()}
        self.missing = set()

    def v(self, row, backend, algo, mode="compute"):
        key = row + (backend, algo, mode)
        if key not in self.stats:
            self.missing.add(key)
            return float("nan")
        return self.stats[key]["median"]


# ---------------------------------------------------------------------------- formatting
def ce(cells, row, backend, algo):
    return f"{cells.v(row, backend, algo):.2f} / {cells.v(row, backend, algo, 'end-to-end'):.2f}"


def c(cells, row, backend, algo):
    return f"{cells.v(row, backend, algo):.2f}"


def x(a, b):
    return f"{a / b:.2f}x"


def table(header, columns, cells, rows=ROWS):
    """columns: list of functions row -> str. Returns markdown lines."""
    lines = ["| Model / pose | " + " | ".join(header) + " |",
             "|---|" + "---:|" * len(header)]
    for model, pose in rows:
        row = (model, pose)
        lines.append(f"| {model} / {pose} | " + " | ".join(col(row) for col in columns) + " |")
    return lines


def simulation_table(cells, scenario):
    v = cells.v
    algorithm = f"SE-Euler-{scenario}"

    def simulation_value(row, backend):
        return f"{v(row, backend, algorithm, 'rollout'):.2f}"

    def simulation_ratio(row):
        return x(v(row, "Pinocchio", algorithm, "rollout"),
                 v(row, "CPU", algorithm, "rollout"))

    # Host rows (CPU/CPU-loop/SIMD/Pinocchio) report one number: they
    # always reset the whole rollout state on the host between rollouts, so
    # there is no separate transfer-only cost to split out. CUDA rows keep
    # the compute/end-to-end split used everywhere else in this report,
    # since a device-resident reset (compute) vs. a host re-upload
    # (end-to-end) is exactly the kind of transfer-cost difference that
    # split exists to show.
    return (
        ["CPU ns/step", "CPU loop ns/step", "SIMD ns/step", "CUDA-f64 C / E",
         "CUDA-f32 C / E", "Pinocchio ns/step", "Pinocchio / CPU"],
        [lambda r: simulation_value(r, "CPU"),
         lambda r: simulation_value(r, "CPU-loop"),
         lambda r: simulation_value(r, "SIMD"),
         lambda r: ce(cells, r, "CUDA-f64", algorithm),
         lambda r: ce(cells, r, "CUDA-f32", algorithm),
         lambda r: simulation_value(r, "Pinocchio"), simulation_ratio])


def build_tables(cells, robot_counts, simulation_only=False):
    v = cells.v
    T = {}

    if simulation_only:
        return {f"simulation-{scenario}": simulation_table(cells, scenario)
                for scenario in SIMULATION_SCENARIOS}

    def rnea_like(algo):
        loop_n = robot_counts.get("CPU-loop", 32)
        return (["CPU C / E", f"CPU loop ({loop_n})", "SIMD C / E", "Pinocchio C"],
                [lambda r: ce(cells, r, "CPU", algo), lambda r: c(cells, r, "CPU-loop", algo),
                 lambda r: ce(cells, r, "SIMD", algo), lambda r: c(cells, r, "Pinocchio", algo)])

    T["rnea"] = rnea_like("RNEA")
    T["aba"] = rnea_like("ABA")
    T["crba"] = rnea_like("CRBA")

    # Analytical derivatives: compute-only timings (ns per robot) for every backend, one table
    # per algorithm (ratios are in the speed-up table).
    for key, algo in (("rnea", "RNEA-deriv"), ("minv", "Minv"), ("aba", "ABA-deriv")):
        T[f"derivatives-{key}"] = (
            ["CPU", "SIMD", "CUDA f64", "CUDA f32", "Pinocchio"],
            [lambda r, b=b, a=algo: c(cells, r, b, a)
             for b in ("CPU", "SIMD", "CUDA-f64", "CUDA-f32", "Pinocchio")])

    def triple(algo, label):
        return ([f"CPU {label}", f"SIMD {label}", f"Pinocchio {label}"],
                [lambda r: ce(cells, r, "CPU", algo), lambda r: ce(cells, r, "SIMD", algo),
                 lambda r: c(cells, r, "Pinocchio", algo)])

    def concat(*parts):
        headers, columns = [], []
        for h, cols in parts:
            headers += h
            columns += cols
        return headers, columns

    def pair(algo, label):
        return ([f"CPU {label}", f"SIMD {label}"],
                [lambda r: ce(cells, r, "CPU", algo), lambda r: ce(cells, r, "SIMD", algo)])

    T["host-fk"] = concat(triple("FK", "FK"), triple("FramePose", "frame pose"),
                          triple("FK+Frames", "FK + frames"))
    T["host-motions"] = concat(
        triple("BodyVel", "body vel"), pair("FrameVelAll", "frame vel all"),
        triple("FrameVelTarget", "frame vel target"), triple("BodyAcc", "body acc"),
        pair("FrameAccAll", "frame acc all"), triple("FrameAccTarget", "frame acc target"))

    def tree():
        return (["CPU tree", "SIMD tree", "Pinocchio tree full / cached"],
                [lambda r: ce(cells, r, "CPU", "JacobianTree"),
                 lambda r: ce(cells, r, "SIMD", "JacobianTree"),
                 lambda r: f"{v(r, 'Pinocchio', 'JacobianTree'):.2f} / "
                           f"{v(r, 'Pinocchio', 'JacobianTree-cached'):.2f}"])

    T["host-jacobians"] = concat(
        tree(), triple("BodyJac-L", "body J-L"), triple("BodyJac-W", "body J-W"),
        triple("FrameJac-L", "frame J-L"), triple("FrameJac-W", "frame J-W"))

    # Center of mass and Jacobian time derivatives (com_benchmark). Skipped when the results
    # predate that benchmark, so older result directories still produce their tables.
    have_com = any(key[3] == "COM-state" for key in cells.stats)
    if have_com:
        T["host-com"] = concat(triple("COM", "COM"), triple("COM-state", "COM state"))
        T["host-com-jacobians"] = concat(triple("COM-Jac", "COM J"), triple("COM-JacDot", "COM Jdot"))
        T["host-jacdot"] = concat(
            triple("JacDotTree", "tree"), triple("BodyJacDot-L", "body Jdot-L"),
            triple("BodyJacDot-W", "body Jdot-W"), triple("FrameJacDot-L", "frame Jdot-L"),
            triple("FrameJacDot-W", "frame Jdot-W"))
        T["host-jacdot-cached"] = (
            ["CPU body Jdot-L", "SIMD body Jdot-L", "Pinocchio body Jdot-L",
             "CPU frame Jdot-L", "SIMD frame Jdot-L", "Pinocchio frame Jdot-L",
             "CPU COM Jdot", "SIMD COM Jdot"],
            [lambda r, b=b: c(cells, r, b, "BodyJacDot-L-cached") for b in ("CPU", "SIMD", "Pinocchio")]
            + [lambda r, b=b: c(cells, r, b, "FrameJacDot-L-cached") for b in ("CPU", "SIMD", "Pinocchio")]
            + [lambda r, b=b: c(cells, r, b, "COM-JacDot-cached") for b in ("CPU", "SIMD")])

    for prec, label in (("CUDA-f64", "f64"), ("CUDA-f32", "f32")):
        def cu(*algos, prec=prec):
            return [lambda r, a=a: ce(cells, r, prec, a) for a in algos]
        T[f"cuda-{label}-dynamics"] = (["RNEA", "ABA", "CRBA"], cu("RNEA", "ABA", "CRBA"))
        T[f"cuda-{label}-fk"] = (["FK", "Frame pose", "FK + frames"], cu("FK", "FramePose", "FK+Frames"))
        T[f"cuda-{label}-motions"] = (
            ["Body velocity", "Frame velocity all", "Frame velocity target", "Body acceleration",
             "Frame acceleration all", "Frame acceleration target"],
            cu("BodyVel", "FrameVelAll", "FrameVelTarget", "BodyAcc", "FrameAccAll", "FrameAccTarget"))
        T[f"cuda-{label}-jacobians"] = (
            ["Tree", "Body J-L", "Body J-W", "Frame J-L", "Frame J-W"],
            cu("JacobianTree", "BodyJac-L", "BodyJac-W", "FrameJac-L", "FrameJac-W"))
        if have_com:
            T[f"cuda-{label}-com"] = (
                ["COM", "COM state", "COM J", "COM Jdot"],
                cu("COM", "COM-state", "COM-Jac", "COM-JacDot"))
            T[f"cuda-{label}-jacdot"] = (
                ["Tree", "Body Jdot-L", "Body Jdot-W", "Frame Jdot-L", "Frame Jdot-W"],
                cu("JacDotTree", "BodyJacDot-L", "BodyJacDot-W", "FrameJacDot-L", "FrameJacDot-W"))
            T[f"cuda-{label}-jacdot-cached"] = (
                ["Body Jdot-L cached", "Frame Jdot-L cached", "COM Jdot cached"],
                [lambda r, a=a: c(cells, r, prec, a)
                 for a in ("BodyJacDot-L-cached", "FrameJacDot-L-cached", "COM-JacDot-cached")])

    # Matrix-free products: "product / dense baseline" on the CPU and SIMD backends, the
    # product alone on CUDA, and the dense baseline on Pinocchio (which has no products).
    def product(name, dense, pinocchio=True):
        def pair(backend):
            return lambda r: f"{v(r, backend, name):.2f} / {v(r, backend, dense):.2f}"
        headers = [f"{name} CPU / dense", f"{name} SIMD / dense", f"{name} CUDA f64",
                   f"{name} CUDA f32"]
        columns = [pair("CPU"), pair("SIMD"), lambda r: c(cells, r, "CUDA-f64", name),
                   lambda r: c(cells, r, "CUDA-f32", name)]
        if pinocchio:
            headers.append(f"{name} Pinocchio dense")
            columns.append(lambda r: c(cells, r, "Pinocchio", dense))
        return headers, columns

    have_products = any(key[3] == "RNEA-jvp" for key in cells.stats)
    if have_products:
        T["jvp-dynamics"] = concat(product("RNEA-jvp", "RNEA-deriv+CRBA+matvec"),
                                   product("ABA-jvp", "ABA-deriv+matvec"))
        T["jvp-mass"] = concat(product("M-matvec", "CRBA+matvec"),
                               product("Minv-matvec", "Minv+matvec"))
        T["vjp-dynamics"] = concat(product("RNEA-vjp", "RNEA-deriv+CRBA+matvec^T"),
                                   product("ABA-vjp", "ABA-deriv+matvec^T"))
        T["vjp-mass"] = concat(product("M-matvec-vjp", "CRBA+FD(2nv)+matvec", False),
                               product("Minv-matvec-vjp", "Minv+FD(2nv)+matvec", False))

    for scenario in SIMULATION_SCENARIOS:
        algorithm = f"SE-Euler-{scenario}"
        if any(key[2:] == ("CPU", algorithm, "rollout") for key in cells.stats):
            T[f"simulation-{scenario}"] = simulation_table(cells, scenario)

    # speed-ups: P = Pinocchio / CPU, S = CPU / SIMD, C64 / C32 = CPU (double) / CUDA
    def psc(algo, pin_algo=None, cpu_algo=None):
        def f(r):
            cpu = v(r, "CPU", cpu_algo or algo)
            return " / ".join([x(v(r, "Pinocchio", pin_algo or algo), cpu),
                               x(cpu, v(r, "SIMD", cpu_algo or algo)),
                               x(cpu, v(r, "CUDA-f64", cpu_algo or algo)),
                               x(cpu, v(r, "CUDA-f32", cpu_algo or algo))])
        return f

    def sc(algo):
        def f(r):
            cpu = v(r, "CPU", algo)
            return " / ".join([x(cpu, v(r, "SIMD", algo)), x(cpu, v(r, "CUDA-f64", algo)),
                               x(cpu, v(r, "CUDA-f32", algo))])
        return f

    S = "P / S / C64 / C32"
    T["speedup-dynamics"] = ([f"RNEA {S}", f"ABA {S}", f"CRBA {S}"],
                            [psc("RNEA"), psc("ABA"), psc("CRBA")])
    T["speedup-derivatives"] = (
        [f"RNEA-deriv {S}", f"Minv {S}", f"ABA-deriv {S}"],
        [psc("RNEA-deriv"), psc("Minv"), psc("ABA-deriv")])
    T["speedup-pose"] = ([f"FK {S}", f"Frame pose {S}", f"FK + frames {S}"],
                         [psc("FK"), psc("FramePose"), psc("FK+Frames")])
    T["speedup-motions"] = (
        [f"Body velocity {S}", "Frame velocity all S / C64 / C32", f"Frame velocity target {S}",
         f"Body acceleration {S}", "Frame acceleration all S / C64 / C32",
         f"Frame acceleration target {S}"],
        [psc("BodyVel"), sc("FrameVelAll"), psc("FrameVelTarget"), psc("BodyAcc"),
         sc("FrameAccAll"), psc("FrameAccTarget")])
    T["speedup-jacobians"] = (
        [f"Tree {S}", f"Body J-L {S}", f"Body J-W {S}", f"Frame J-L {S}", f"Frame J-W {S}"],
        [psc("JacobianTree", pin_algo="JacobianTree-cached"), psc("BodyJac-L"), psc("BodyJac-W"),
         psc("FrameJac-L"), psc("FrameJac-W")])
    if have_com:
        T["speedup-com"] = (
            [f"COM {S}", f"COM state {S}", f"COM J {S}", f"COM Jdot {S}"],
            [psc("COM"), psc("COM-state"), psc("COM-Jac"), psc("COM-JacDot")])
        T["speedup-jacdot"] = (
            [f"Tree {S}", f"Body Jdot-L {S}", f"Body Jdot-W {S}", f"Frame Jdot-L {S}",
             f"Frame Jdot-W {S}"],
            [psc("JacDotTree"), psc("BodyJacDot-L"), psc("BodyJacDot-W"), psc("FrameJacDot-L"),
             psc("FrameJacDot-W")])
    return T


# ---------------------------------------------------------------------------- ranges
def speedup_ranges(cells):
    """Min-max of each speed-up over all model/pose rows, so prose can cite generated numbers."""
    v = cells.v
    ops = [("RNEA", "RNEA", "RNEA"), ("ABA", "ABA", "ABA"), ("CRBA", "CRBA", "CRBA"),
           ("Forward kinematics", "FK", "FK"),
           ("Frame poses", "FramePose", "FramePose"), ("FK + frames", "FK+Frames", "FK+Frames"),
           ("Body velocity", "BodyVel", "BodyVel"), ("Target frame velocity", "FrameVelTarget", "FrameVelTarget"),
           ("Body acceleration", "BodyAcc", "BodyAcc"), ("Target frame acceleration", "FrameAccTarget", "FrameAccTarget"),
           ("Jacobian tree (cached)", "JacobianTree", "JacobianTree-cached"),
           ("Body Jacobian, local (with FK)", "BodyJac-L", "BodyJac-L"),
           ("Body Jacobian, world (with FK)", "BodyJac-W", "BodyJac-W"),
           ("Frame Jacobian, local (with FK)", "FrameJac-L", "FrameJac-L"),
           ("Frame Jacobian, world (with FK)", "FrameJac-W", "FrameJac-W")]
    lines = ["| Operation | P: Articulus vs Pinocchio | S: SIMD vs scalar | C64: CUDA f64 vs scalar | C32: CUDA f32 vs scalar |",
             "|---|---:|---:|---:|---:|"]

    def span(values):
        return f"{min(values):.2f}x - {max(values):.2f}x"

    for label, algo, pin_algo in ops:
        columns = [[], [], [], []]
        for model, pose in ROWS:
            r = (model, pose)
            cpu = v(r, "CPU", algo)
            columns[0].append(v(r, "Pinocchio", pin_algo) / cpu)
            columns[1].append(cpu / v(r, "SIMD", algo))
            columns[2].append(cpu / v(r, "CUDA-f64", algo))
            columns[3].append(cpu / v(r, "CUDA-f32", algo))
        lines.append(f"| {label} | " + " | ".join(span(c_) for c_ in columns) + " |")
    for label, algo in (("RNEA derivatives", "RNEA-deriv"), ("Mass-matrix inverse", "Minv"),
                        ("ABA derivatives", "ABA-deriv")):
        columns = [[], [], [], []]
        for model, pose in ROWS:
            r = (model, pose)
            cpu = v(r, "CPU", algo)
            columns[0].append(v(r, "Pinocchio", algo) / cpu)
            columns[1].append(cpu / v(r, "SIMD", algo))
            columns[2].append(cpu / v(r, "CUDA-f64", algo))
            columns[3].append(cpu / v(r, "CUDA-f32", algo))
        lines.append(f"| {label} | " + " | ".join(span(c_) for c_ in columns) + " |")
    return lines


# ---------------------------------------------------------------------------- derivatives ranges
def derivative_ranges(cells):
    """Articulus time / Pinocchio time (below 1 = Articulus faster), min-max over all rows."""
    v = cells.v
    lines = ["| Algorithm | Articulus time / Pinocchio time |", "|---|---:|"]
    for label, algo in (("RNEA derivatives", "RNEA-deriv"), ("Mass-matrix inverse", "Minv"),
                        ("ABA derivatives", "ABA-deriv")):
        ratios = [v(r, "CPU", algo) / v(r, "Pinocchio", algo) for r in ROWS]
        lines.append(f"| {label} | {min(ratios):.2f}x - {max(ratios):.2f}x |")
    return lines


# ---------------------------------------------------------------------------- precision gain
def cuda_precision_gain(cells):
    """CUDA double time / CUDA float time per operation (compute and end-to-end), min-max over rows."""
    v = cells.v
    ops = [("RNEA", "RNEA"), ("ABA", "ABA"), ("CRBA", "CRBA"), ("Forward kinematics", "FK"), ("Frame poses", "FramePose"),
           ("Body velocity", "BodyVel"), ("Body acceleration", "BodyAcc"),
           ("Target frame velocity", "FrameVelTarget"), ("Jacobian tree", "JacobianTree"),
           ("Body Jacobian, local (with FK)", "BodyJac-L"), ("Frame Jacobian, local (with FK)", "FrameJac-L")]
    lines = ["| Operation | Compute: f64 time / f32 time | End-to-end: f64 time / f32 time |", "|---|---:|---:|"]
    for label, algo in ops:
        cols = []
        for mode in ("compute", "end-to-end"):
            ratios = [v((m, p), "CUDA-f64", algo, mode) / v((m, p), "CUDA-f32", algo, mode) for m, p in ROWS]
            cols.append(f"{min(ratios):.2f}x - {max(ratios):.2f}x")
        lines.append(f"| {label} | {cols[0]} | {cols[1]} |")
    return lines


# ---------------------------------------------------------------------------- cached Jacobians
def cached_jacobians(cells):
    """Body Jacobian (local) from q (includes the support-path FK) versus with cached poses."""
    v = cells.v

    def pair(r, backend, algo):
        return f"{v(r, backend, algo):.2f} / {v(r, backend, algo + '-cached'):.2f}"

    header = ["CPU with FK / cached", "SIMD with FK / cached", "CUDA f64 with FK / cached",
              "CUDA f32 with FK / cached"]
    columns = [lambda r, b=b: pair(r, b, "BodyJac-L") for b in ("CPU", "SIMD", "CUDA-f64", "CUDA-f32")]
    return table(header, columns, cells)


# ---------------------------------------------------------------------------- cached derivatives
def cached_jacobian_derivatives(cells):
    """Body Jacobian derivative (local) from (q, v) (poses and velocities included) versus with
    the cached poses, velocities and joint caches."""
    v = cells.v

    def pair(r, backend, algo):
        return f"{v(r, backend, algo):.2f} / {v(r, backend, algo + '-cached'):.2f}"

    header = ["CPU with kinematics / cached", "SIMD with kinematics / cached",
              "CUDA f64 with kinematics / cached", "CUDA f32 with kinematics / cached"]
    columns = [lambda r, b=b: pair(r, b, "BodyJacDot-L") for b in ("CPU", "SIMD", "CUDA-f64", "CUDA-f32")]
    return table(header, columns, cells)


# ---------------------------------------------------------------------------- variability
def variability(cells, reps):
    """Markdown summary of the run-to-run spread, (p90 - p10) / median per cell."""
    groups = collections.defaultdict(list)
    cell_spread = []
    for key, s in cells.stats.items():
        if s["n"] >= 2 and s["median"] > 0:
            spread = (s["p90"] - s["p10"]) / s["median"]
            groups[(key[2], key[4])].append(spread)
            cell_spread.append((spread, key))
    lines = [f"Spread of a cell = (p90 - p10) / median over the {reps} repetitions.", "",
             "| Backend | Mode | Cells | Median spread | p90 of spread | Worst spread |",
             "|---|---|---:|---:|---:|---:|"]
    for backend in BACKENDS:
        for mode in ("compute", "end-to-end", "rollout"):
            xs = groups.get((backend, mode))
            if xs:
                lines.append(f"| {backend} | {mode} | {len(xs)} | {statistics.median(xs) * 100:.1f}% | "
                             f"{percentile(xs, 90) * 100:.1f}% | {max(xs) * 100:.1f}% |")
    lines += ["", "Noisiest cells:", "",
              "| Cell | Median (ns/robot) | p10 | p90 | Spread |", "|---|---:|---:|---:|---:|"]
    for spread, key in sorted(cell_spread, reverse=True)[:10]:
        s = cells.stats[key]
        model, pose, backend, algo, mode = key
        lines.append(f"| {model} / {pose}, {backend} {algo} ({mode}) | {s['median']:.2f} | "
                     f"{s['p10']:.2f} | {s['p90']:.2f} | {spread * 100:.0f}% |")
    return lines


# ---------------------------------------------------------------------------- cross-library
def parse_compare(directory):
    """{(family, model, precision, backend, algorithm, mode, robots): ns per robot} from the CSV
    files of the Python scripts (bard_benchmark.py, frax_benchmark.py, grid_benchmark.py,
    grid_backward_benchmark.py, python_overhead.py, problem_benchmark.py --csv). One run each, so these cells are single
    measurements, except that python_overhead.py keeps the fastest of its rounds. A later row of
    the same cell replaces an earlier one; a mode "oom" row (problem_benchmark.py) has no time and
    marks the batch at which a library ran out of device memory."""
    data = {}
    for path in sorted(glob.glob(os.path.join(directory, "*.csv"))):
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle):
                key = (row["family"], row["model"], row["precision"], row["backend"],
                       row["algorithm"], row["mode"], int(row["robots"]))
                data[key] = None if row["mode"] == "oom" else float(row["ns_per_robot"])
    return data


def ns(value):
    if value is None:
        return "-"
    return f"{value:.0f}" if value >= 100 else f"{value:.1f}"


def versus(other, articulus):
    """'other / articulus (other/articulus x)': above 1x means Articulus is faster."""
    if other is None or articulus is None:
        return f"{ns(other)} / {ns(articulus)}"
    return f"{ns(other)} / {ns(articulus)} ({other / articulus:.1f}x)"


def compare_tables(data):
    blocks = {}
    groups = sorted({(k[0], k[1], k[2]) for k in data})

    def get(family, model, precision, backend, algorithm, mode, robots):
        return data.get((family, model, precision, backend, algorithm, mode, robots))

    def robots_of(family, model, precision):
        return sorted({k[6] for k in data if k[:3] == (family, model, precision)})

    def block(header, rows):
        return (["| Robots | " + " | ".join(header) + " |", "|---:|" + "---:|" * len(header)]
                + ["| " + " | ".join(row) + " |" for row in rows])

    for family, model, precision in groups:
        robots = robots_of(family, model, precision)
        g = lambda backend, algo, mode, n: get(family, model, precision, backend, algo, mode, n)
        if family == "bard":
            ops = ("Jacobian", "RNEA", "ABA", "CRBA")
            header = [h for op in ops for h in (f"{op} Bard / Articulus CPU",
                                                 f"{op} Bard / Articulus CUDA")]
            rows = [[str(n)] + [cell for op in ops for cell in (
                versus(g("Bard-CPU", op, "compute", n), g("Articulus-SIMD", op, "compute", n)),
                versus(g("Bard-CUDA", op, "compute", n), g("Articulus-CUDA", op, "compute", n)))]
                for n in robots]
        elif family == "frax":
            ops = ("RNEA", "ABA", "CRBA", "RNEA-VJP", "ABA-VJP")
            header = [h for op in ops for h in (f"{op} frax / Articulus CPU",
                                                 f"{op} frax / Articulus CUDA")]
            rows = [[str(n)] + [cell for op in ops for cell in (
                versus(g("frax-CPU", op, "compute", n), g("Articulus-SIMD", op, "compute", n)),
                versus(g("frax-CUDA", op, "compute", n), g("Articulus-CUDA", op, "compute", n)))]
                for n in robots]
        elif family == "grid":
            ops = ("RNEA", "ABA", "CRBA", "Minv")
            header = [h for op in ops for h in (f"{op} GRiD / Articulus CUDA E",
                                                 f"{op} Articulus CUDA C")]
            rows = [[str(n)] + [cell for op in ops for cell in (
                versus(g("GRiD", op, "end-to-end", n), g("Articulus-CUDA", op, "end-to-end", n)),
                ns(g("Articulus-CUDA", op, "compute", n)))] for n in robots]
        elif family == "grid_backward":
            ops = ("ABA", "RNEA")
            header = [h for op in ops for h in (f"{op} GRiD-torch / Articulus CUDA E",
                                                 f"{op} Articulus CUDA C",
                                                 f"{op} Articulus SIMD")]
            rows = [[str(n)] + [cell for op in ops for cell in (
                versus(g("GRiD-torch", op, "backward", n), g("Articulus-CUDA", op, "end-to-end", n)),
                ns(g("Articulus-CUDA", op, "compute", n)),
                ns(g("Articulus-SIMD-t1", op, "backward", n)))] for n in robots]
        else:
            continue
        blocks[f"compare-{family.replace('_', '-')}-{model}-{precision}"] = block(header, rows)

    blocks.update(problem_tables(data))

    overhead = sorted(k for k in data if k[0] == "python_overhead" and not k[3].startswith("C++/"))
    if overhead:
        lines = ["| Model | Precision | Algorithm | Python call | Robots | Python ns/robot "
                 "| C++ ns/robot | Python - C++ |", "|---|---|---|---|---:|---:|---:|---:|"]
        for family, model, precision, backend, algorithm, mode, robots in overhead:
            python = data[(family, model, precision, backend, algorithm, mode, robots)]
            cpp = data.get((family, model, precision, "C++/" + backend, algorithm, mode, robots))
            lines.append(f"| {model} | {precision} | {algorithm} | `{backend}` | {robots} "
                         f"| {ns(python)} | {ns(cpp)} | {'-' if cpp is None else ns(python - cpp)} |")
        blocks["compare-python-overhead"] = lines
    return blocks


# The whole-problem columns: (header, backend, modes tried in order). Articulus's CUDA rows of the
# rollout problems are CUDA graphs (mode cuda-graph), with the eager rows beside them; its trajopt
# rows are one native batched call per iteration, which a graph would not change.
PROBLEM_COLUMNS = [("Articulus CPU", "Articulus-CPU", ("end-to-end",)),
                   ("Articulus torch CPU", "Articulus torch-CPU", ("end-to-end",)),
                   ("frax CPU", "frax-CPU", ("end-to-end",)),
                   ("Bard CPU", "Bard-CPU", ("end-to-end",)),
                   ("Articulus CUDA", "Articulus-CUDA", ("cuda-graph", "end-to-end")),
                   ("Articulus CUDA eager", "Articulus-CUDA", ("eager",)),
                   ("GRiD", "GRiD-CUDA", ("end-to-end",)),
                   ("frax CUDA", "frax-CUDA", ("end-to-end",)),
                   ("Bard CUDA", "Bard-CUDA", ("end-to-end",))]


# The trajopt problems with device-resident inputs and outputs (mode device-resident), beside
# Articulus's own iteration from host inputs to host outputs.
RESIDENT_COLUMNS = [("Articulus CUDA, host I/O", "Articulus-CUDA", ("end-to-end",)),
                    ("Articulus CUDA", "Articulus-CUDA", ("device-resident",)),
                    ("GRiD", "GRiD-CUDA", ("device-resident",)),
                    ("frax CUDA", "frax-CUDA", ("device-resident",))]


def ms(value):
    return f"{value:.3g}" if value < 1000 else f"{value:.0f}"


def problem_tables(data):
    """problems-<problem>-<model>-<precision>: milliseconds per whole batch, the fastest of each
    row in bold, OOM from the batch at which a library ran out of device memory; a library with
    no row for a problem has no column."""
    blocks = {}
    groups = sorted({(k[4], k[1], k[2]) for k in data if k[0] == "problems"})
    resident = sorted({(k[4], k[1], k[2]) for k in data
                       if k[0] == "problems" and k[5] == "device-resident"})
    jobs = [(group, PROBLEM_COLUMNS, "") for group in groups]
    jobs += [(group, RESIDENT_COLUMNS, "-resident") for group in resident]
    for (problem, model, precision), table_columns, suffix in jobs:
        def get(backend, mode, robots):
            value = data.get(("problems", model, precision, backend, problem, mode, robots))
            return None if value is None else value * robots / 1e6

        def out_of_memory(backend, robots):
            return any(k[:6] == ("problems", model, precision, backend, problem, "oom")
                       and k[6] <= robots for k in data)

        robots = sorted({k[6] for k in data
                         if k[0] == "problems" and (k[4], k[1], k[2]) == (problem, model, precision)})
        graphed = any(get("Articulus-CUDA", "cuda-graph", n) is not None for n in robots)
        columns = []
        for header, backend, modes in table_columns:
            if modes == ("eager",):
                if not graphed:
                    continue
                modes = ("end-to-end",)
            values = []
            for n in robots:
                value = next((v for v in (get(backend, mode, n) for mode in modes)
                              if v is not None), None)
                values.append("OOM" if value is None and out_of_memory(backend, n) else value)
            if any(v is not None for v in values):
                columns.append((header, values))
        rows = []
        for i, n in enumerate(robots):
            times = [values[i] for _, values in columns if isinstance(values[i], float)]
            best = min(times) if times else None
            cells = []
            for _, values in columns:
                value = values[i]
                if isinstance(value, float):
                    cells.append(f"**{ms(value)}**" if value == best else ms(value))
                else:
                    cells.append("-" if value is None else value)
            rows.append([str(n)] + cells)
        header = [name for name, _ in columns]
        blocks[f"problems-{problem.replace('_', '-')}-{model}-{precision}{suffix}"] = (
            ["| Robots | " + " | ".join(header) + " |", "|---:|" + "---:|" * len(header)]
            + ["| " + " | ".join(row) + " |" for row in rows])
    return blocks


# ---------------------------------------------------------------------------- document
def rewrite_blocks(text, blocks):
    for block_id, lines in blocks.items():
        pattern = re.compile(rf"(<!-- bench:begin {re.escape(block_id)} -->\n).*?(<!-- bench:end {re.escape(block_id)} -->)",
                             re.S)
        if not pattern.search(text):
            print(f"warning: no marker block '{block_id}' in the document", file=sys.stderr)
            continue
        text = pattern.sub(lambda m: m.group(1) + "\n".join(lines) + "\n" + m.group(2), text)
    return text


def write_csv(path, cells):
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "pose", "backend", "algorithm", "mode", "n", "min", "p10", "p25",
                         "median", "p75", "p90", "max"])
        for key in sorted(cells.stats):
            s = cells.stats[key]
            writer.writerow(list(key) + [s["n"]] + [f"{s[k]:.3f}" for k in
                                                   ("min", "p10", "p25", "median", "p75", "p90", "max")])


def pinocchio_ratios(cells, algo):
    """{model/pose row: Pinocchio time / Articulus scalar-CPU time}: above 1 means Articulus is faster."""
    return {r: cells.v(r, "Pinocchio", algo) / cells.v(r, "CPU", algo) for r in ROWS}


def pinocchio_table(cells):
    models = [("Arm", "neutral"), ("A1", "neutral"), ("G1", "neutral"), ("Go2", "neutral"),
              ("Panda", "neutral"), ("Talos", "neutral")]
    ops = [("RNEA", "RNEA"), ("ABA", "ABA"), ("CRBA", "CRBA"), ("Forward kinematics", "FK"),
           ("Frame poses", "FramePose"), ("Target frame velocity", "FrameVelTarget"),
           ("RNEA derivatives", "RNEA-deriv"), ("ABA derivatives", "ABA-deriv"),
           ("Mass-matrix inverse", "Minv")]
    lines = [r"\begin{center}", r"\small", r"\setlength{\tabcolsep}{5pt}",
             r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
             "Pinocchio / Articulus CPU & " + " & ".join(m for m, _ in models) + r" & All rows\\",
             r"\midrule"]
    for label, algo in ops:
        ratios = pinocchio_ratios(cells, algo)
        lines.append(f"{label} & " + " & ".join(f"{ratios[r]:.2f}" for r in models)
                     + f" & {min(ratios.values()):.2f}--{max(ratios.values()):.2f}\\\\")
    return lines + [r"\bottomrule", r"\end{tabular}", r"\end{center}"]


def write_figures(path, cells):
    """Macros for the Pinocchio figures in the guide's prose, so they cannot drift from the report."""
    def faster(algo):
        ratios = pinocchio_ratios(cells, algo).values()
        return f"{min(ratios):.2f}--{max(ratios):.2f}"

    def slower(algo):
        ratios = pinocchio_ratios(cells, algo).values()
        return f"{1 / max(ratios):.2f}--{1 / min(ratios):.2f}"

    crba = pinocchio_ratios(cells, "CRBA")
    behind = [100 * (1 - ratio) for r, ratio in crba.items() if r[0] in ("A1", "Go2")]
    macros = [("benchPinRneaDerivFaster", faster("RNEA-deriv")),
              ("benchPinAbaDerivFaster", faster("ABA-deriv")),
              ("benchPinMinvSlower", slower("Minv")),
              ("benchPinCrbaQuadrupedBehind", f"{min(behind):.0f}--{max(behind):.0f}")]
    with open(path, "w") as handle:
        handle.write("% Generated by scripts/benchmarks/make_tables.py; do not edit by hand.\n")
        for name, value in macros:
            handle.write(rf"\newcommand{{\{name}}}{{{value}}}" + "\n")


def doc_ratios(text, block_id):
    """{(column header, robots): ratio} of the 'other / articulus (Rx)' cells of one report table."""
    match = re.search(rf"<!-- bench:begin {re.escape(block_id)} -->\n(.*?)<!-- bench:end", text, re.S)
    if not match:
        sys.exit(f"no marker block '{block_id}' in the document")
    rows = [[cell.strip() for cell in line.strip("|").split("|")]
            for line in match.group(1).splitlines()]
    ratios = {}
    for row in rows[2:]:
        for header, cell in zip(rows[0][1:], row[1:]):
            found = re.search(r"\(([0-9.]+)x\)$", cell)
            if found:
                ratios[(header, int(row[0]))] = float(found.group(1))
    return ratios


def write_cross_library(path, text):
    """Summarize the cross-library tables of the report: each cell is the min-max ratio over G1 and
    Go2 in both precisions, other library / Articulus, so above 1 means Articulus is faster."""
    def gather(family):
        merged = collections.defaultdict(list)
        for model in ("go2", "g1"):
            for precision in ("float", "double"):
                for key, ratio in doc_ratios(text, f"compare-{family}-{model}-{precision}").items():
                    merged[key].append(ratio)
        return merged

    def span(values):
        return f"{min(values):.1f}--{max(values):.1f}"

    def summary(title, rows, columns):
        lines = [r"\begin{center}", r"\small", r"\setlength{\tabcolsep}{5pt}",
                 r"\begin{tabular}{@{}l" + "r" * len(columns) + r"@{}}", r"\toprule",
                 f"{title} & " + " & ".join(label for label, _ in columns) + r"\\", r"\midrule"]
        for label, cell in rows:
            lines.append(f"{label} & " + " & ".join(span(cell(key)) for _, key in columns) + r"\\")
        return lines + [r"\bottomrule", r"\end{tabular}", r"\end{center}", ""]

    def ahead(merged):
        values = [ratio for ratios in merged.values() for ratio in ratios]
        return sum(ratio > 1 for ratio in values), sum(ratio < 1 for ratio in values), len(values)

    bard, frax, grid, backward = (gather("bard"), gather("frax"), gather("grid"),
                                  gather("grid-backward"))
    lines = ["% Generated by scripts/benchmarks/make_tables.py; do not edit by hand."]
    lines += summary(
        "Bard / Articulus",
        [(op, lambda key, op=op: bard[(f"{op} Bard / Articulus {key[0]}", key[1])])
         for op in ("Jacobian", "RNEA", "ABA", "CRBA")],
        [("CPU, 1", ("CPU", 1)), ("CPU, 256", ("CPU", 256)), ("CPU, 4096", ("CPU", 4096)),
         ("CUDA, 1", ("CUDA", 1)), ("CUDA, 256", ("CUDA", 256)), ("CUDA, 4096", ("CUDA", 4096))])
    lines += summary(
        "frax / Articulus",
        [(op.replace("-", " "), lambda key, op=op: frax[(f"{op} frax / Articulus {key[0]}", key[1])])
         for op in ("RNEA", "ABA", "CRBA", "RNEA-VJP", "ABA-VJP")],
        [("CPU, 1", ("CPU", 1)), ("CPU, 256", ("CPU", 256)), ("CPU, 4096", ("CPU", 4096)),
         ("CUDA, 1", ("CUDA", 1)), ("CUDA, 256", ("CUDA", 256)), ("CUDA, 4096", ("CUDA", 4096))])
    lines += summary(
        "GRiD / Articulus",
        [(op, lambda n, op=op: grid[(f"{op} GRiD / Articulus CUDA E", n)])
         for op in ("RNEA", "ABA", "CRBA", "Minv")],
        [(str(n), n) for n in (1, 256, 1024, 4096)])
    lines += summary(
        "GRiD-torch backward / Articulus",
        [(f"{op} VJP", lambda n, op=op: backward[(f"{op} GRiD-torch / Articulus CUDA E", n)])
         for op in ("RNEA", "ABA")],
        [(str(n), n) for n in (1, 256, 1024, 4096)])
    counts = [ahead(bard), ahead(frax), ahead(grid), ahead(backward)]
    lines += [
        f"Articulus is ahead in {counts[0][0]} of the {counts[0][2]} Bard cells of the full tables and "
        f"behind in {counts[0][1]}; ahead in {counts[1][0]} of the {counts[1][2]} frax cells and behind in "
        f"{counts[1][1]}; ahead in {counts[2][0]} of the {counts[2][2]} GRiD cells and behind in "
        f"{counts[2][1]}; and ahead in {counts[3][0]} of the {counts[3][2]} GRiD backward-pass cells and "
        f"behind in {counts[3][1]}. Any other cell rounds to $1.0\\times$."]
    with open(path, "w") as handle:
        handle.write("\n".join(lines) + "\n")


def write_teaser(path, cells, reps):
    row = ("Go2", "neutral")
    v = cells.v
    algos = [("RNEA", "RNEA"), ("ABA", "ABA"), ("Forward kinematics", "FK")]
    lines = [r"% Generated by scripts/benchmarks/make_tables.py; do not edit by hand.",
             r"\begin{center}", r"\small", r"\setlength{\tabcolsep}{5pt}",
             r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
             r"Operation (ns/robot) & CPU & SIMD & CUDA f64 & CUDA f32 & Pinocchio\\",
             r"\midrule"]
    facts = {}
    for label, algo in algos:
        cpu, simd = v(row, "CPU", algo), v(row, "SIMD", algo)
        g64, g32, pin = v(row, "CUDA-f64", algo), v(row, "CUDA-f32", algo), v(row, "Pinocchio", algo)
        lines.append(f"{label} & {cpu:.2f} & {simd:.2f} & {g64:.2f} & {g32:.2f} & {pin:.2f}\\\\")
        facts[algo] = (cpu / simd, cpu / g64, cpu / g32, pin / cpu)
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}", ""]
    r, a, f = facts["RNEA"], facts["ABA"], facts["FK"]

    def versus_pinocchio(ratio):
        return rf"${ratio:.2f}\times$ faster" if ratio >= 1 else rf"${1 / ratio:.2f}\times$ slower"

    tv = [v(row, b, "FrameVelTarget") for b in ("CPU", "SIMD", "CUDA-f64")]
    ta = [v(row, b, "FrameAccTarget") for b in ("CPU", "SIMD", "CUDA-f64")]
    lines += [
        rf"In this snapshot, the SIMD path is about ${r[0]:.2f}\times$ faster than scalar for RNEA and the",
        rf"CUDA compute path is about ${r[1]:.1f}\times$ faster per robot in double precision and",
        rf"${r[2]:.1f}\times$ in single precision (the f32 column uses single precision while every other",
        rf"column uses double, so it is a different-precision comparison). For ABA the corresponding factors",
        rf"are about ${a[0]:.2f}\times$, ${a[1]:.1f}\times$ and ${a[2]:.1f}\times$; for forward kinematics they are",
        rf"about ${f[0]:.2f}\times$, ${f[1]:.1f}\times$ and ${f[2]:.1f}\times$. Against the scalar Pinocchio",
        rf"reference, Articulus is about {versus_pinocchio(r[3])} for RNEA, {versus_pinocchio(a[3])} for ABA and",
        rf"{versus_pinocchio(f[3])} for forward kinematics on this pose. A target",
        rf"frame velocity query takes ${tv[0]:.2f}$~ns on scalar CPU, ${tv[1]:.2f}$~ns per SIMD batch robot,",
        rf"and ${tv[2]:.2f}$~ns per CUDA (f64) robot; target acceleration takes ${ta[0]:.2f}$~ns, ${ta[1]:.2f}$~ns,",
        rf"and ${ta[2]:.2f}$~ns, respectively. These are compute-only comparisons: end-to-end CUDA timings",
        r"include transfers, and all measurements use the same valid pose and fixed-joint policy for the",
        rf"rows shown. Every value is the median of {reps} repetitions.",
        "",
        r"The ratio to Pinocchio over the benchmarked models, compute-only and on the scalar CPU path, is",
        r"below; above $1$ means Articulus is faster. The Go2 column is its neutral pose, and the last",
        r"column also covers the standing and crouched poses.",
        "",
    ]
    lines += pinocchio_table(cells)
    with open(path, "w") as handle:
        handle.write("\n".join(lines) + "\n")
    write_figures(os.path.join(os.path.dirname(path), "benchmark_figures.tex"), cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", help="directory written by run_benchmarks.sh")
    parser.add_argument("--doc", help="markdown document with bench:begin/bench:end blocks")
    parser.add_argument("--csv", help="write per-cell statistics here")
    parser.add_argument("--tex", help="write the LaTeX benchmark teaser here")
    parser.add_argument("--simulation-only", action="store_true",
                        help="rewrite only the multi-step simulation table")
    parser.add_argument("--min-reps", type=int, default=5, help="refuse fewer repetitions (default 5)")
    parser.add_argument("--allow-checksum-mismatch", action="store_true",
                        help="report checksum mismatches but write the tables anyway")
    parser.add_argument("--check-only", action="store_true",
                        help="only cross-check the checksums (any number of repetitions)")
    parser.add_argument("--compare", metavar="DIR",
                        help="only rewrite the cross-library tables, from the --csv files of "
                             "the Python benchmark scripts in DIR")
    parser.add_argument("--cross-library-tex", metavar="PATH",
                        help="write a LaTeX summary of the cross-library tables of --doc here")
    args = parser.parse_args()

    if args.compare:
        blocks = compare_tables(parse_compare(args.compare))
        if not blocks:
            sys.exit(f"no cross-library rows in {args.compare}")
        if args.doc:
            with open(args.doc) as handle:
                text = handle.read()
            with open(args.doc, "w") as handle:
                handle.write(rewrite_blocks(text, blocks))
        print(f"{len(blocks)} cross-library tables: {', '.join(sorted(blocks))}")

    if args.cross_library_tex:
        if not args.doc:
            parser.error("--cross-library-tex needs --doc")
        with open(args.doc) as handle:
            write_cross_library(args.cross_library_tex, handle.read())

    if args.compare or (args.cross_library_tex and not args.results):
        return

    if not args.results:
        parser.error("--results is required (unless --compare or --cross-library-tex is given)")
    data, reps, robot_counts, mismatches = parse_results(args.results)
    if mismatches:
        print(f"{len(mismatches)} checksum mismatches:", file=sys.stderr)
        for line in mismatches[:50]:
            print("  " + line, file=sys.stderr)
        if not args.allow_checksum_mismatch:
            sys.exit("checksums disagree between backends (see above)")
    if args.check_only:
        print(f"checksums agree: {reps} repetitions, {len(data)} cells")
        return
    if reps < args.min_reps:
        sys.exit(f"only {reps} repetitions found; medians and percentiles need at least {args.min_reps} "
                 f"(use --min-reps to override)")
    cells = Cells(data)
    tables = build_tables(cells, robot_counts, args.simulation_only)
    if args.simulation_only:
        if not any(key[2] == "CPU" and key[3].startswith("SE-Euler-")
                   and key[4] == "rollout" for key in data):
            sys.exit("no simulation measurements found")
    blocks = {tid: table(header, columns, cells,
                         SIMULATION_ROWS if tid.startswith("simulation-") else ROWS)
              for tid, (header, columns) in tables.items()}
    if not args.simulation_only:
        blocks["variability"] = variability(cells, reps)
        blocks["speedup-ranges"] = speedup_ranges(cells)
        blocks["jacobian-cached"] = cached_jacobians(cells)
        blocks["cuda-precision-gain"] = cuda_precision_gain(cells)
        blocks["derivatives-ranges"] = derivative_ranges(cells)
        if any(key[3] == "COM-state" for key in cells.stats):
            blocks["jacobian-derivative-cached"] = cached_jacobian_derivatives(cells)
    if cells.missing:
        sys.exit(f"missing measurements ({len(cells.missing)}), e.g. {sorted(cells.missing)[:3]}")

    if args.doc:
        with open(args.doc) as handle:
            text = handle.read()
        with open(args.doc, "w") as handle:
            handle.write(rewrite_blocks(text, blocks))
    if args.csv:
        write_csv(args.csv, cells)
    if args.tex:
        write_teaser(args.tex, cells, reps)
    print(f"{reps} repetitions, {len(cells.stats)} cells; "
          f"cells per repetition count: {dict(collections.Counter(s['n'] for s in cells.stats.values()))}")


if __name__ == "__main__":
    main()
