#!/usr/bin/env python3
"""Turn raw benchmark repetitions into the tables of the benchmark pages (docs/benchmarks/).

    scripts/benchmarks/make_tables.py --results bench-results \\
        --doc docs/benchmarks/*.md docs/benchmarks/results/*.md --csv docs/benchmarks_data.csv \\
        --tex docs/implementation/benchmark_teaser.tex

    scripts/benchmarks/make_tables.py --results bench-results --preview preview/

`--tex` also writes benchmark_figures.tex next to the teaser: LaTeX macros for the Pinocchio
figures quoted in the prose of the implementation guide. `--cross-library-tex PATH` turns the
cross-library tables of `--doc` into a LaTeX summary, with or without `--compare`. `--preview DIR`
writes DIR/benchmarks.md, a standalone document with every generated block (and the CSV), for
reviewing a run without touching the docs.

`--results` is the directory written by run_benchmarks.sh (rep1/, rep2/, ..., each holding
the `--output csv` files of articulus_benchmarks and articulus_cuda_benchmarks; a repetition may
hold only some of the backends). Every table cell is the MEDIAN over the repetitions (separate
processes) that measured it, in nanoseconds per robot. Cells are keyed by model, pose, backend,
batch size (robots), algorithm and mode. Host rows of a float run are keyed as "<backend>-f32"
(CUDA rows already name their precision). Tables in the document live between marker comments,
and only what is between them is rewritten:

    <!-- bench:begin TABLE_ID -->
    ...generated...
    <!-- bench:end TABLE_ID -->

Every family gets the same layout: one table per robot (rows = the family's algorithms, columns
= CPU, Pinocchio, SIMD 1/8/16 threads, CUDA f64/f32, compute mode, at the OPERATING_POINT batch
size for the batched backends), each robot's table in a collapsible <details> block
(family-<family>), plus a compact end-to-end table (CUDA end-to-end time / compute time,
family-<family>-end-to-end; the host backends are compute only). The CSV holds n / min / p10 / p25 / median / p75 / p90 / max for
every measured cell (percentiles by linear interpolation), and a variability summary is
generated too.

Before writing anything the checksums are cross-checked: within one repetition, every row
of an algorithm (same model, pose, precision and scenario) must report the same checksum on
every backend and batch size, to a relative tolerance (CHECKSUM_TOLERANCE). A mismatch means two
backends computed different things and is an error unless --allow-checksum-mismatch is given.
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

# Table columns: (backend key, header). CPU and Pinocchio are single-robot rows; the others are
# read at the OPERATING_POINT batch size. CPU-<N>T and Pinocchio-<N>T run the scalar algorithm
# over a whole batch on N threads (dynamics and derivatives only; compute only); a table shows
# a column only where it has cells.
COLUMNS = (("CPU", "CPU"), ("Pinocchio", "Pinocchio"), ("CPU-8T", "CPU 8T"),
           ("CPU-16T", "CPU 16T"), ("Pinocchio-8T", "Pinocchio 8T"),
           ("Pinocchio-16T", "Pinocchio 16T"), ("SIMD", "SIMD 1T"), ("SIMD-8T", "SIMD 8T"),
           ("SIMD-16T", "SIMD 16T"), ("CUDA-f64", "CUDA f64"), ("CUDA-f32", "CUDA f32"))
SINGLE_ROBOT = ("CPU", "Pinocchio", "CPU-f32", "Pinocchio-f32")
# The only backends with end-to-end rows: a host backend's inputs and outputs already live in host
# memory, so the host rows are compute only.
END_TO_END_BACKENDS = ("CUDA-f64", "CUDA-f32")
# Backends without the "-cached" query rows: Pinocchio and the batched loops.
NO_CACHED_ROWS = ("Pinocchio", "CPU-8T", "CPU-16T", "Pinocchio-8T", "Pinocchio-16T")
OPERATING_POINT = 4096
# The speed-up summary's second batch size: small batches, where a launch or the threads' dispatch
# weighs more per robot, so that the summary shows both regimes.
SMALL_OPERATING_POINT = 256
BACKENDS = ("CPU", "Pinocchio", "CPU-8T", "CPU-16T", "Pinocchio-8T", "Pinocchio-16T", "SIMD",
            "SIMD-8T", "SIMD-16T", "CUDA-f64", "CUDA-f32", "CPU-f32", "SIMD-f32", "SIMD-8T-f32",
            "SIMD-16T-f32")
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
FAMILIES = (("dynamics", "Dynamics"), ("derivatives", "Analytical derivatives"),
            ("jvp", "Jacobian-vector products"), ("vjp", "Vector-Jacobian products"),
            ("kinematics", "Kinematics"), ("jacobian", "Jacobians and their time derivatives"),
            ("center_of_mass", "Center of mass"), ("centroidal", "Centroidal dynamics"),
            ("contacts", "Contacts"), ("simulation", "Simulation (ns per step)"))


# ---------------------------------------------------------------------------- parsing
def backend_key(row):
    backend = row["backend"]
    if row["precision"] == "float" and not backend.startswith("CUDA"):
        return backend + "-f32"
    return backend


def rep_directories(results):
    reps = sorted(glob.glob(os.path.join(results, "rep*")),
                  key=lambda p: int(re.sub(r"\D", "", os.path.basename(p)) or 0))
    if not reps:
        sys.exit(f"no rep*/ directories in {results}")
    return reps


def parse_results(results):
    """-> ({(model, pose, backend, robots, algo, mode): [ns per robot, one per repetition]},
           num_reps, {family: [algorithms in order of appearance]}, [checksum mismatches])"""
    data = collections.defaultdict(list)
    algorithms = collections.OrderedDict()
    mismatches = []
    reps = rep_directories(results)
    for rep in reps:
        seen = {}
        checksums = collections.defaultdict(list)
        for path in sorted(glob.glob(os.path.join(rep, "*.csv"))):
            with open(path, newline="") as handle:
                for row in csv.DictReader(handle):
                    model = NAMES.get(row["model"])
                    # A process that was stopped leaves a truncated last line.
                    if model is None or None in row.values():
                        continue
                    backend = backend_key(row)
                    robots = int(row["robots"])
                    family = algorithms.setdefault(row["family"], [])
                    if row["algorithm"] not in family:
                        family.append(row["algorithm"])
                    seen[(model, row["pose"], backend, robots, row["algorithm"], row["mode"])] = \
                        float(row["ns_per_robot"])
                    if row["checksum"]:
                        group = (model, row["pose"], row["precision"], row["scenario"],
                                 row["algorithm"])
                        checksums[group].append(
                            (f"{backend}@{robots}", row["mode"], float(row["checksum"])))
        for key, value in seen.items():
            data[key].append(value)
        mismatches += check_checksums(os.path.basename(rep), checksums)
    return data, len(reps), algorithms, mismatches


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
    def __init__(self, data, operating_point=OPERATING_POINT, small_operating_point=SMALL_OPERATING_POINT):
        self.data = data
        self.stats = {k: summarize(v) for k, v in data.items()}
        self.operating_point = operating_point
        self.small_operating_point = small_operating_point
        self.missing = set()

    def robots_for(self, backend):
        return 1 if backend in SINGLE_ROBOT else self.operating_point

    def get(self, row, backend, algo, mode="compute", robots=None):
        """The median, or None when the cell was not measured. A simulation row's host time
        is its "rollout" mode; it stands in for "compute"."""
        robots = self.robots_for(backend) if robots is None else robots
        for m in (mode, "rollout") if mode == "compute" else (mode,):
            s = self.stats.get(row + (backend, robots, algo, m))
            if s is not None:
                return s["median"]
        return None

    def v(self, row, backend, algo, mode="compute", robots=None):
        """Like get(), but a missing cell is recorded (and NaN): for cells a table needs."""
        value = self.get(row, backend, algo, mode, robots)
        if value is None:
            self.missing.add(row + (backend, robots or self.robots_for(backend), algo, mode))
            return float("nan")
        return value


# ---------------------------------------------------------------------------- formatting
def fmt(value):
    """ns with three significant digits (no exponent), '-' when missing."""
    if value is None or value != value:
        return "-"
    if value < 10:
        return f"{value:.2f}"
    if value < 100:
        return f"{value:.1f}"
    return f"{value:,.0f}"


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


def present_columns(cells, family_algorithms, rows):
    """The COLUMNS with at least one measured cell for these algorithms."""
    return [(b, h) for b, h in COLUMNS
            if any(cells.get(r, b, a) is not None for r in rows for a in family_algorithms)]


def robot_table(cells, row, algorithms, columns):
    """Rows = algorithms, columns = backends, ns per robot (compute); the fastest in bold."""
    lines = ["| Algorithm | " + " | ".join(h for _, h in columns) + " |",
             "|---|" + "---:|" * len(columns)]
    for algo in algorithms:
        values = [cells.get(row, b, algo) for b, _ in columns]
        if all(value is None for value in values):
            continue
        best = min(value for value in values if value is not None)
        lines.append(f"| {algo} | " + " | ".join(
            f"**{fmt(value)}**" if value == best else fmt(value) for value in values) + " |")
    return lines


def family_tables(cells, family, algorithms):
    """One <details> block per robot (model / pose) with the family's compute times."""
    rows = SIMULATION_ROWS if family == "simulation" else ROWS
    columns = present_columns(cells, algorithms, rows)
    lines = [f"ns per robot{' per step' if family == 'simulation' else ''}, compute only; "
             f"CPU and Pinocchio run one robot, the batched backends {cells.operating_point} "
             "robots. Fastest in bold; - = not available.", ""]
    for index, row in enumerate(rows):
        open_attribute = " open" if index == 0 else ""
        lines += [f"<details markdown=\"1\"{open_attribute}><summary>{row[0]} / {row[1]}</summary>", ""]
        lines += robot_table(cells, row, algorithms, columns)
        lines += ["", "</details>", ""]
    return lines[:-1]


def end_to_end_table(cells, family, algorithms):
    """End-to-end time / compute time, per algorithm and backend: the median over the robots
    (min - max in parentheses). None when the family has no end-to-end rows."""
    rows = SIMULATION_ROWS if family == "simulation" else ROWS
    backends = [(b, h) for b, h in COLUMNS if b in END_TO_END_BACKENDS]
    body = []
    used = set()
    for algo in algorithms:
        cells_text = []
        for backend, _ in backends:
            ratios = []
            for row in rows:
                compute = cells.get(row, backend, algo)
                end_to_end = cells.get(row, backend, algo, "end-to-end")
                if compute and end_to_end:
                    ratios.append(end_to_end / compute)
            if ratios:
                used.add(backend)
                cells_text.append(f"{statistics.median(ratios):.2f}x "
                                  f"({min(ratios):.2f}-{max(ratios):.2f})")
            else:
                cells_text.append("-")
        if any(text != "-" for text in cells_text):
            body.append((algo, cells_text))
    if not body:
        return None
    keep = [i for i, (b, _) in enumerate(backends) if b in used]
    lines = ["CUDA end-to-end time (inputs uploaded, outputs downloaded) / compute time: median "
             "over the robots (min-max). The host backends are compute only.", "",
             "| Algorithm | " + " | ".join(backends[i][1] for i in keep) + " |",
             "|---|" + "---:|" * len(keep)]
    for algo, texts in body:
        lines.append(f"| {algo} | " + " | ".join(texts[i] for i in keep) + " |")
    return lines


def sweep_table(cells, row, algo, backends=("SIMD", "SIMD-8T", "SIMD-16T", "CUDA-f64", "CUDA-f32")):
    """ns per robot over the batch sizes for one algorithm."""
    robots = sorted({k[3] for k in cells.stats if k[:2] == row and k[4] == algo
                     and k[2] in backends})
    headers = [h for b, h in COLUMNS if b in backends]
    lines = ["| Robots | " + " | ".join(headers) + " |", "|---:|" + "---:|" * len(headers)]
    for n in robots:
        lines.append(f"| {n} | " + " | ".join(fmt(cells.get(row, b, algo, robots=n))
                                             for b in backends) + " |")
    return lines


def build_tables(cells, algorithms):
    blocks = {}
    for family, _ in FAMILIES:
        if family not in algorithms:
            continue
        blocks[f"family-{family}"] = family_tables(cells, family, algorithms[family])
        end_to_end = end_to_end_table(cells, family, algorithms[family])
        if end_to_end:
            blocks[f"family-{family}-end-to-end"] = end_to_end
    for algo in ("ABA", "ABA-deriv"):
        if any(k[4] == algo for k in cells.stats):
            blocks[f"sweep-g1-{algo.lower()}"] = sweep_table(cells, ("G1", "neutral"), algo)
    return blocks


# ---------------------------------------------------------------------------- ranges
# Headline algorithms of the speed-up summary: (label, Articulus algorithm, Pinocchio algorithm).
HEADLINE = [("RNEA", "RNEA", "RNEA"), ("ABA", "ABA", "ABA"), ("CRBA", "CRBA", "CRBA"),
            ("RNEA derivatives", "RNEA-deriv", "RNEA-deriv"),
            ("ABA derivatives", "ABA-deriv", "ABA-deriv"), ("Mass-matrix inverse", "Minv", "Minv"),
            ("Forward kinematics", "FK", "FK"), ("Frame poses", "FramePose", "FramePose"),
            ("FK + frames", "FK+Frames", "FK+Frames"), ("Body velocity", "BodyVel", "BodyVel"),
            ("Target frame velocity", "FrameVelTarget", "FrameVelTarget"),
            ("Body acceleration", "BodyAcc", "BodyAcc"),
            ("Target frame acceleration", "FrameAccTarget", "FrameAccTarget"),
            ("Jacobian tree (cached)", "JacobianTree", "JacobianTree-cached"),
            ("Body Jacobian, local (with FK)", "BodyJac-L", "BodyJac-L"),
            ("Frame Jacobian, local (with FK)", "FrameJac-L", "FrameJac-L"),
            ("COM Jacobian", "COM-Jac", "COM-Jac"),
            ("Constrained ABA", "Constrained-ABA", "Constrained-ABA"),
            ("Constrained ABA derivatives", "Constrained-ABA-deriv", "Constrained-ABA-deriv"),
            ("Centroidal derivatives", "Centroidal-deriv", "Centroidal-deriv")]


# Every thread count of a backend: a batched backend is compared against the fastest of them, per
# robot at the operating point, so that a speed-up is never one GPU or 16 SIMD threads against a
# single CPU thread. The 1-thread CPU and Pinocchio cells are their single-robot rows (the loop
# over a batch on one thread costs the same per robot).
THREAD_COUNTS = {"CPU": ("CPU", "CPU-8T", "CPU-16T"),
                 "Pinocchio": ("Pinocchio", "Pinocchio-8T", "Pinocchio-16T"),
                 "SIMD": ("SIMD", "SIMD-8T", "SIMD-16T")}


def best(cells, row, backend, algo, robots=None):
    """The fastest compute time per robot of `backend` ("CPU", "Pinocchio" or "SIMD") over its
    thread counts, at `robots` (default: the operating point; the single-robot cells stay one
    robot). None when the 1-thread cell is absent (the library has no such algorithm); NaN,
    recorded as missing, when a threaded cell is: the speed-up would not be fair without it."""
    variants = THREAD_COUNTS[backend]

    def at(b):
        return None if b in SINGLE_ROBOT else robots

    if cells.get(row, variants[0], algo, robots=at(variants[0])) is None:
        return None
    values = [cells.v(row, b, algo, robots=at(b)) for b in variants]
    return float("nan") if any(value != value for value in values) else min(values)


# The batched backends of the speed-up summary, each against the best Pinocchio and the best
# Articulus scalar CPU: (key, header); "SIMD" is SIMD on its best thread count.
SPEEDUP_BATCHED = [("SIMD", "SIMD"), ("CUDA-f64", "CUDA f64"), ("CUDA-f32", "CUDA f32")]


def batched_time(cells, row, backend, algo, robots=None):
    if backend == "SIMD":
        return best(cells, row, "SIMD", algo, robots)
    return cells.get(row, backend, algo, robots=robots)


def speedup_ranges(cells):
    """The speed-up summary at the small and the large operating points, one table each."""
    lines = ["Speed-up ranges over the robots, compute only, per robot. P: one robot on one thread "
             "each (the same in both tables). The batched columns: the best Pinocchio or the best "
             "Articulus scalar CPU, each looping over the same batch on its fastest of 1, 8 and 16 "
             "threads, against the batched backend (SIMD on its fastest thread count).", ""]
    # The small batch is a CPU regime: a CUDA launch is spread over too few robots there, so
    # that table has the SIMD columns only.
    tables = ((cells.small_operating_point, SPEEDUP_BATCHED[:1]),
              (cells.operating_point, SPEEDUP_BATCHED))
    for index, (robots, batched) in enumerate(tables):
        if index:
            lines.append("")
        lines += [f"**{robots} robots**", ""] + speedup_table(cells, robots, batched)
    return lines


def speedup_table(cells, robots, batched=SPEEDUP_BATCHED):
    """Min-max of each speed-up over all model/pose rows at `robots`, so prose can cite generated
    numbers. P = Pinocchio / CPU, one robot on one thread each. The batched columns are the best
    Pinocchio or the best Articulus scalar CPU (each on its fastest of 1, 8 and 16 threads) / the
    batched backend (SIMD on its fastest thread count), per robot."""
    v = cells.get
    lines = ["| Operation | P: Articulus vs Pinocchio | "
             + " | ".join(f"{h} vs best Pinocchio | {h} vs best CPU" for _, h in batched)
             + " |",
             "|---|" + "---:|" * (1 + 2 * len(batched))]

    def span(values):
        values = [value for value in values if value == value]
        return f"{min(values):.2f}x - {max(values):.2f}x" if values else "-"

    for label, algo, pin_algo in HEADLINE:
        if not any(v(r, "CPU", algo) for r in ROWS):
            continue
        columns = [[] for _ in range(1 + 2 * len(batched))]
        for r in ROWS:
            cpu = v(r, "CPU", algo)
            if cpu is None:
                continue
            pin = v(r, "Pinocchio", pin_algo)
            if pin is not None:
                columns[0].append(pin / cpu)
            pin_best = best(cells, r, "Pinocchio", pin_algo, robots)
            cpu_best = best(cells, r, "CPU", algo, robots)
            for i, (b, _) in enumerate(batched):
                value = batched_time(cells, r, b, algo, robots)
                if value is None:
                    continue
                if pin_best is not None:
                    columns[1 + 2 * i].append(pin_best / value)
                columns[2 + 2 * i].append(cpu_best / value)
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
def cached_pairs(cells, algo, label):
    """`algo` from the inputs versus `algo`-cached (cached kinematics), per backend."""
    v = cells.v

    def pair(r, backend):
        return f"{fmt(v(r, backend, algo))} / {fmt(v(r, backend, algo + '-cached'))}"

    backends = [(b, h) for b, h in COLUMNS if b not in NO_CACHED_ROWS]
    header = [f"{h} {label} / cached" for _, h in backends]
    columns = [lambda r, b=b: pair(r, b) for b, _ in backends]
    return table(header, columns, cells)


# ---------------------------------------------------------------------------- variability
def variability(cells, reps):
    """Markdown summary of the run-to-run spread, (p90 - p10) / median per cell."""
    groups = collections.defaultdict(list)
    counts = collections.defaultdict(set)
    cell_spread = []
    for key, s in cells.stats.items():
        if s["n"] >= 2 and s["median"] > 0:
            spread = (s["p90"] - s["p10"]) / s["median"]
            groups[(key[2], key[5])].append(spread)
            counts[(key[2], key[5])].add(s["n"])
            cell_spread.append((spread, key))
    lines = [f"Spread of a cell = (p90 - p10) / median over the repetitions (processes) that "
             f"measured it ({reps} repetition directories; the Reps column gives how many "
             "measured each backend's cells). Every batch size counts as its own cell.", "",
             "| Backend | Mode | Reps | Cells | Median spread | p90 of spread | Worst spread |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for backend in BACKENDS:
        for mode in ("compute", "end-to-end", "rollout"):
            xs = groups.get((backend, mode))
            if xs:
                n = "/".join(str(n) for n in sorted(counts[(backend, mode)]))
                lines.append(f"| {backend} | {mode} | {n} | {len(xs)} | "
                             f"{statistics.median(xs) * 100:.1f}% | "
                             f"{percentile(xs, 90) * 100:.1f}% | {max(xs) * 100:.1f}% |")
    lines += ["", "Noisiest cells:", "",
              "| Cell | Median (ns/robot) | p10 | p90 | Spread |", "|---|---:|---:|---:|---:|"]
    for spread, key in sorted(cell_spread, reverse=True)[:10]:
        s = cells.stats[key]
        model, pose, backend, robots, algo, mode = key
        lines.append(f"| {model} / {pose}, {backend} x{robots} {algo} ({mode}) | {fmt(s['median'])} | "
                     f"{fmt(s['p10'])} | {fmt(s['p90'])} | {spread * 100:.0f}% |")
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
def rewrite_blocks(text, blocks, found=None):
    for block_id, lines in blocks.items():
        pattern = re.compile(rf"(<!-- bench:begin {re.escape(block_id)} -->\n).*?(<!-- bench:end {re.escape(block_id)} -->)",
                             re.S)
        if not pattern.search(text):
            if found is None:
                print(f"warning: no marker block '{block_id}' in the document", file=sys.stderr)
            continue
        if found is not None:
            found.add(block_id)
        text = pattern.sub(lambda m: m.group(1) + "\n".join(lines) + "\n" + m.group(2), text)
    return text


def rewrite_docs(paths, blocks):
    """Rewrite the marker blocks of every document in `paths`; a block may live in any of them."""
    found = set()
    for path in paths:
        with open(path) as handle:
            text = handle.read()
        with open(path, "w") as handle:
            handle.write(rewrite_blocks(text, blocks, found))
    for block_id in blocks:
        if block_id not in found:
            print(f"warning: no marker block '{block_id}' in the documents", file=sys.stderr)


def read_docs(paths):
    text = ""
    for path in paths:
        with open(path) as handle:
            text += handle.read() + "\n"
    return text


def write_csv(path, cells):
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "pose", "backend", "robots", "algorithm", "mode", "n", "min", "p10", "p25",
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
             r"\begin{center}", r"\small", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{Pinocchio} & \multicolumn{2}{c}{Articulus CPU} & SIMD"
             r" & \multicolumn{2}{c}{CUDA}\\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-6}\cmidrule(l){7-8}",
             r"Operation (ns/robot) & 1T & best & 1T & best & best & f64 & f32\\",
             r"\midrule"]
    facts = {}
    for label, algo in algos:
        pin, cpu = v(row, "Pinocchio", algo), v(row, "CPU", algo)
        pin_best, cpu_best = best(cells, row, "Pinocchio", algo), best(cells, row, "CPU", algo)
        simd = best(cells, row, "SIMD", algo)
        g64, g32 = v(row, "CUDA-f64", algo), v(row, "CUDA-f32", algo)
        lines.append(f"{label} & {pin:.2f} & {pin_best:.2f} & {cpu:.2f} & {cpu_best:.2f} & "
                     f"{simd:.2f} & {g64:.2f} & {g32:.2f}\\\\")
        # (vs best Pinocchio: SIMD, CUDA f64, CUDA f32), (vs best CPU: the same), P
        facts[algo] = ((pin_best / simd, pin_best / g64, pin_best / g32),
                       (cpu_best / simd, cpu_best / g64, cpu_best / g32), pin / cpu)
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}", ""]
    r, a, f = facts["RNEA"], facts["ABA"], facts["FK"]

    def versus_pinocchio(ratio):
        return rf"${ratio:.2f}\times$ faster" if ratio >= 1 else rf"${1 / ratio:.2f}\times$ slower"

    def factors(x):
        return rf"${x[0]:.1f}\times$, ${x[1]:.1f}\times$ and ${x[2]:.1f}\times$"

    tv = [v(row, "CPU", "FrameVelTarget"), best(cells, row, "SIMD", "FrameVelTarget"),
          v(row, "CUDA-f64", "FrameVelTarget")]
    ta = [v(row, "CPU", "FrameAccTarget"), best(cells, row, "SIMD", "FrameAccTarget"),
          v(row, "CUDA-f64", "FrameAccTarget")]
    lines += [
        r"The batched columns are compared with the best CPU baseline, not with one thread: ``best''",
        r"is the fastest of 1, 8 and 16 threads, the scalar algorithms of Pinocchio and Articulus",
        r"looped over the batch with one robot per call. In this snapshot, against the best Pinocchio,",
        rf"SIMD (on its best thread count), CUDA in double precision and CUDA in single precision are",
        rf"about {factors(r[0])} faster per robot for RNEA, {factors(a[0])} for ABA, and",
        rf"{factors(f[0])} for forward kinematics (the f32 column uses single precision while every",
        r"other column uses double, so it is a different-precision comparison). Against Articulus's own",
        rf"scalar algorithms on their best thread count the factors are {factors(r[1])} for RNEA,",
        rf"{factors(a[1])} for ABA, and {factors(f[1])} for forward kinematics. One robot on one",
        rf"thread each, Articulus is about {versus_pinocchio(r[2])} than Pinocchio for RNEA,",
        rf"{versus_pinocchio(a[2])} for ABA and {versus_pinocchio(f[2])} for forward kinematics on",
        rf"this pose. A target frame velocity query takes ${tv[0]:.2f}$~ns on scalar CPU,",
        rf"${tv[1]:.2f}$~ns per SIMD batch robot, and ${tv[2]:.2f}$~ns per CUDA (f64) robot; target",
        rf"acceleration takes ${ta[0]:.2f}$~ns, ${ta[1]:.2f}$~ns, and ${ta[2]:.2f}$~ns, respectively.",
        r"These are compute-only comparisons: end-to-end CUDA timings include transfers, and all",
        r"measurements use the same valid pose and fixed-joint policy for the rows shown. Every value",
        rf"is the median of up to {reps} repetitions; the batched and threaded columns are per robot",
        rf"at {cells.operating_point} robots.",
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


def preview_document(blocks, reps, cells):
    """A standalone markdown with every generated block, family tables first."""
    lines = ["# Benchmark preview", "",
             f"Generated by scripts/benchmarks/make_tables.py --preview: {reps} repetition "
             f"directories, {len(cells.stats)} cells, operating point {cells.operating_point} "
             "robots. Every block below is what the docs' `bench:begin ID` marker of the same "
             "ID would receive.", ""]
    titles = dict(FAMILIES)
    order = [f"family-{family}" for family, _ in FAMILIES]
    for block_id in order:
        if block_id not in blocks:
            continue
        family = block_id[len("family-"):]
        lines += [f"## {titles[family]}", "", f"<!-- bench:begin {block_id} -->"]
        lines += blocks[block_id] + [f"<!-- bench:end {block_id} -->", ""]
        e2e = block_id + "-end-to-end"
        if e2e in blocks:
            lines += [f"### {titles[family]}: end-to-end", "", f"<!-- bench:begin {e2e} -->"]
            lines += blocks[e2e] + [f"<!-- bench:end {e2e} -->", ""]
    lines += ["## Other blocks", ""]
    for block_id in sorted(blocks):
        if block_id in order or block_id.endswith("-end-to-end") and block_id[:-11] in order:
            continue
        lines += [f"### {block_id}", "", f"<!-- bench:begin {block_id} -->"]
        lines += blocks[block_id] + [f"<!-- bench:end {block_id} -->", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", help="directory written by run_benchmarks.sh")
    parser.add_argument("--doc", nargs="+",
                        help="markdown documents with bench:begin/bench:end blocks (each block in one of them)")
    parser.add_argument("--csv", help="write per-cell statistics here")
    parser.add_argument("--tex", help="write the LaTeX benchmark teaser here")
    parser.add_argument("--preview", metavar="DIR",
                        help="write DIR/benchmarks.md (every generated block in a standalone "
                             "document) and DIR/benchmarks_data.csv; the docs are not touched")
    parser.add_argument("--operating-point", type=int, default=OPERATING_POINT,
                        help=f"batch size of the batched columns (default {OPERATING_POINT})")
    parser.add_argument("--small-operating-point", type=int, default=SMALL_OPERATING_POINT,
                        help="second batch size of the speed-up summary "
                             f"(default {SMALL_OPERATING_POINT})")
    parser.add_argument("--min-reps", type=int, default=5, help="refuse fewer repetitions (default 5)")
    parser.add_argument("--allow-checksum-mismatch", action="store_true",
                        help="report checksum mismatches but write the tables anyway")
    parser.add_argument("--allow-missing", action="store_true",
                        help="write the tables even when cells they need were not measured "
                             "(shown as -), e.g. for a partial run")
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
            rewrite_docs(args.doc, blocks)
        print(f"{len(blocks)} cross-library tables: {', '.join(sorted(blocks))}")

    if args.cross_library_tex:
        if not args.doc:
            parser.error("--cross-library-tex needs --doc")
        write_cross_library(args.cross_library_tex, read_docs(args.doc))

    if args.compare or (args.cross_library_tex and not args.results):
        return

    if not args.results:
        parser.error("--results is required (unless --compare or --cross-library-tex is given)")
    data, reps, algorithms, mismatches = parse_results(args.results)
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
    cells = Cells(data, args.operating_point, args.small_operating_point)
    blocks = build_tables(cells, algorithms)
    blocks["variability"] = variability(cells, reps)
    blocks["speedup-ranges"] = speedup_ranges(cells)
    blocks["derivatives-ranges"] = derivative_ranges(cells)
    blocks["cuda-precision-gain"] = cuda_precision_gain(cells)
    blocks["jacobian-cached"] = cached_pairs(cells, "BodyJac-L", "with FK")
    blocks["frame-jacobian-cached"] = cached_pairs(cells, "FrameJac-L", "with FK")
    blocks["jacobian-derivative-cached"] = cached_pairs(cells, "BodyJacDot-L", "with kinematics")
    if cells.missing and not args.allow_missing:
        sys.exit(f"missing measurements ({len(cells.missing)}), e.g. {sorted(cells.missing)[:3]}")

    if args.doc:
        rewrite_docs(args.doc, blocks)
    if args.csv:
        write_csv(args.csv, cells)
    if args.tex:
        write_teaser(args.tex, cells, reps)
    if args.preview:
        os.makedirs(args.preview, exist_ok=True)
        with open(os.path.join(args.preview, "benchmarks.md"), "w") as handle:
            handle.write(preview_document(blocks, reps, cells) + "\n")
        write_csv(os.path.join(args.preview, "benchmarks_data.csv"), cells)
    print(f"{reps} repetitions, {len(cells.stats)} cells; "
          f"cells per repetition count: {dict(collections.Counter(s['n'] for s in cells.stats.values()))}")


if __name__ == "__main__":
    main()
