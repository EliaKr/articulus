#!/usr/bin/env python3
"""Turn benchmark repetitions into the tables of the benchmark pages (docs/benchmarks/).

    scripts/benchmarks/make_tables.py --results bench-results --cross cross-results \\
        --problems problem-results --doc docs/benchmarks/*.md \\
        --csv docs/benchmarks_data.csv --tex docs/implementation/benchmark_teaser.tex

    scripts/benchmarks/make_tables.py --results bench-results --cross cross-results \\
        --problems problem-results --preview preview/

Inputs, each a directory of rep1/, rep2/, ... holding CSV files in the C++ executables' schema:
`--results` is run_benchmarks.sh's (the C++ rows, and the Python overhead rows of
python_overhead.py when it ran with --python), `--cross` run_cross_library.sh's (frax, Bard,
GRiD on the individual algorithms) and `--problems` run_problems.sh's (the whole problems of
every library). Every cell is the MEDIAN over the repetitions that measured it. Cells are keyed
by family, model, pose, backend, batch size (robots), algorithm and mode; host rows of a float
run are keyed as "<backend>-f32" (the GPU backends already name their precision).

Generated blocks replace what lies between marker comments in the documents given to --doc:

    <!-- bench:begin BLOCK_ID -->
    ...generated...
    <!-- bench:end BLOCK_ID -->

    algo-<row>          algorithms.md: one block per published C++ row (RNEA, RNEA-deriv, ...):
                        content tabs for 1, 128 and 4096 robots, each with a CPU table (double,
                        every CPU scheme of every library) and a GPU table (compute), the GPU's
                        end-to-end times and the random configuration in collapsibles, and a
                        tab with every model's batch sweep
    problem-<problem>   problems.md: the same layout, milliseconds per whole batch
    overhead-<surface>  overhead.md: what the Python bindings, PyTorch, and JAX add to the C++ call
    variability         methodology.md
    headline            index.md

--tex writes the implementation guide's generated LaTeX next to the given path:
benchmark_teaser.tex (a snapshot table), benchmark_figures.tex (macros quoted in its prose) and
benchmark_cross_library.tex (the ratios to frax, Bard and GRiD). --preview DIR writes every
block into DIR/benchmarks.md (and the CSV) without touching the docs.

Before writing anything the C++ checksums are cross-checked: within one repetition, every row
of an algorithm (same model, pose, precision and scenario) must report the same checksum on
every backend and batch size, to a relative tolerance (CHECKSUM_TOLERANCE); a mismatch is an
error unless --allow-checksum-mismatch is given. The cross-library and problem scripts check
their outputs themselves.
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

# ---------------------------------------------------------------------------- what is shown
# The published model variants (rows of the algorithm tables) and the problems' robots.
MODELS = [("panda", "Panda"), ("panda-mimic", "Panda (mimic)"), ("go2", "Go2"),
          ("go2-floating", "Go2 (floating)"), ("g1", "G1"), ("g1-floating", "G1 (floating)"),
          ("talos", "Talos"), ("talos-floating", "Talos (floating)")]
PROBLEM_MODELS = [("panda", "Panda"), ("go2", "Go2"), ("g1", "G1"), ("talos", "Talos")]
BATCHES = (1, 128, 4096)
# The algorithm rows of algorithms.md: (section, [(row, title)]).
ALGORITHMS = [
    ("RNEA", [("RNEA", "Inverse dynamics"), ("RNEA-deriv", "Dense derivatives"),
              ("RNEA-jvp", "JVP"), ("RNEA-vjp", "VJP")]),
    ("ABA", [("ABA", "Forward dynamics"), ("ABA-deriv", "Dense derivatives"),
             ("ABA-jvp", "JVP"), ("ABA-vjp", "VJP")]),
    ("CRBA", [("CRBA", "Mass matrix"), ("M-matvec", "M x (the JVP)"),
              ("M-matvec-vjp", "VJP of M x")]),
    ("Minv", [("Minv", "Inverse mass matrix"), ("Minv-matvec", "M^-1 x (the JVP)"),
              ("Minv-matvec-vjp", "VJP of M^-1 x")]),
    ("Constrained ABA", [("Constrained-ABA", "Forward dynamics under contacts"),
                         ("Constrained-ABA-deriv", "Dense derivatives"),
                         ("Constrained-ABA-jvp", "JVP"), ("Constrained-ABA-vjp", "VJP")]),
    ("Centroidal dynamics", [("AG", "Centroidal map A_G"), ("CMM", "Centroidal momentum"),
                             ("CMM-jvp", "Centroidal momentum JVP"),
                             ("CMM-vjp", "Centroidal momentum VJP"),
                             ("Centroidal-deriv", "Centroidal dynamics derivatives")]),
]
ROWS = [row for _, rows in ALGORITHMS for row, _ in rows]
PROBLEMS = [("sim", "Fixed-base simulation"),
            ("sim_contacts", "Floating-base simulation with contacts"),
            ("sim_dr", "Domain-randomized simulation"),
            ("trajopt_fd", "Trajectory optimization on forward dynamics"),
            ("trajopt_id", "Trajectory optimization on inverse dynamics"),
            ("bptt", "Backpropagation through time"), ("ik", "Differentiable IK")]

# Columns: (backend, header). CPU and Pinocchio (one robot on one thread) are single-robot rows,
# read at one robot whatever the batch: a batch through them costs the same per robot.
# Dual-surface policy: libraries with both C++/CUDA and Python/PyTorch APIs (Articulus, Pinocchio,
# GRiD) appear on BOTH surfaces; Python-only libraries (frax, Bard) appear on their Python path.
# `grid()` keeps only columns present in the loaded CSVs, so older single-surface runs still work.
CPU_COLUMNS = [
    ("CPU", "CPU (C++)"), ("SIMD", "SIMD (C++)"),
    ("CPU-8T", "CPU 8T (C++)"), ("CPU-16T", "CPU 16T (C++)"),
    ("SIMD-8T", "SIMD 8T (C++)"), ("SIMD-16T", "SIMD 16T (C++)"),
    ("Python-SIMD", "SIMD (Py)"), ("Python-SIMD-8T", "SIMD 8T (Py)"),
    ("Python-SIMD-16T", "SIMD 16T (Py)"),
    ("torch-CPU", "Torch"), ("torch-CPU-8T", "Torch 8T"), ("torch-CPU-16T", "Torch 16T"),
    ("jax-CPU", "JAX"), ("jax-CPU-8T", "JAX 8T"), ("jax-CPU-16T", "JAX 16T"),
    ("Pinocchio", "Pin (C++)"), ("Pinocchio-8T", "Pin 8T (C++)"),
    ("Pinocchio-16T", "Pin 16T (C++)"),
    ("Pinocchio-Python", "Pin (Py)"), ("Pinocchio-Python-8T", "Pin 8T (Py)"),
    ("Pinocchio-Python-16T", "Pin 16T (Py)"),
    ("frax-CPU", "frax"), ("frax-CPU-8T", "frax 8T"), ("frax-CPU-16T", "frax 16T"),
    ("Bard-CPU", "Bard"), ("Bard-CPU-8T", "Bard 8T"), ("Bard-CPU-16T", "Bard 16T"),
]
GPU_COLUMNS = [
    ("CUDA-f32", "Articulus C++ f32"), ("CUDA-f64", "Articulus C++ f64"),
    ("Python-CUDA-f32", "Articulus Py f32"), ("Python-CUDA-f64", "Articulus Py f64"),
    ("torch-CUDA-f32", "Articulus Torch f32"), ("torch-CUDA-f64", "Articulus Torch f64"),
    ("jax-CUDA-f32", "Articulus JAX f32"), ("jax-CUDA-f64", "Articulus JAX f64"),
    ("GRiD-C++-CUDA-f32", "GRiD C++ f32"), ("GRiD-C++-CUDA-f64", "GRiD C++ f64"),
    ("GRiD-CUDA-f32", "GRiD Torch f32"), ("GRiD-CUDA-f64", "GRiD Torch f64"),
    ("frax-CUDA-f32", "frax f32"), ("frax-CUDA-f64", "frax f64"),
    ("Bard-CUDA-f32", "Bard f32"), ("Bard-CUDA-f64", "Bard f64"),
]
SINGLE_ROBOT = ("CPU", "Pinocchio")
# Whole-problem CPU columns: pure C++, Python, and JAX side by side.
PROBLEM_CPU_COLUMNS = [
    ("SIMD-C++", "SIMD (C++)"), ("SIMD-C++-8T", "SIMD 8T (C++)"),
    ("SIMD-C++-16T", "SIMD 16T (C++)"),
    ("CPU-C++", "CPU (C++)"), ("CPU-C++-8T", "CPU 8T (C++)"),
    ("CPU-C++-16T", "CPU 16T (C++)"),
    ("SIMD", "SIMD (Py)"), ("SIMD-8T", "SIMD 8T (Py)"), ("SIMD-16T", "SIMD 16T (Py)"),
    ("CPU", "CPU (Py)"), ("CPU-8T", "CPU 8T (Py)"), ("CPU-16T", "CPU 16T (Py)"),
    ("JAX-CPU", "JAX"), ("JAX-CPU-8T", "JAX 8T"), ("JAX-CPU-16T", "JAX 16T"),
    ("Pinocchio-C++", "Pin (C++)"), ("Pinocchio-C++-8T", "Pin 8T (C++)"),
    ("Pinocchio-C++-16T", "Pin 16T (C++)"),
    ("Pinocchio", "Pin (Py)"), ("Pinocchio-8T", "Pin 8T (Py)"),
    ("Pinocchio-16T", "Pin 16T (Py)"),
    ("frax-CPU", "frax"), ("frax-CPU-8T", "frax 8T"), ("frax-CPU-16T", "frax 16T"),
    ("Bard-CPU", "Bard"), ("Bard-CPU-8T", "Bard 8T"), ("Bard-CPU-16T", "Bard 16T"),
]
PROBLEM_GPU_COLUMNS = [
    ("CUDA-C++-f32", "Articulus C++ f32"), ("CUDA-C++-f64", "Articulus C++ f64"),
    ("CUDA-f32", "Articulus Torch f32"), ("CUDA-f64", "Articulus Torch f64"),
    ("JAX-CUDA-f32", "Articulus JAX f32"), ("JAX-CUDA-f64", "Articulus JAX f64"),
    ("GRiD-C++-CUDA-f32", "GRiD C++ f32"), ("GRiD-C++-CUDA-f64", "GRiD C++ f64"),
    ("GRiD-CUDA-f32", "GRiD Torch f32"), ("GRiD-CUDA-f64", "GRiD Torch f64"),
    ("frax-CUDA-f32", "frax f32"), ("frax-CUDA-f64", "frax f64"),
    ("Bard-CUDA-f32", "Bard f32"), ("Bard-CUDA-f64", "Bard f64"),
]
# A backend's thread counts: speed-ups compare against the fastest of them.
THREAD_COUNTS = {"CPU": ("CPU", "CPU-8T", "CPU-16T"),
                 "Pinocchio": ("Pinocchio", "Pinocchio-8T", "Pinocchio-16T"),
                 "SIMD": ("SIMD", "SIMD-8T", "SIMD-16T"),
                 "jax-CPU": ("jax-CPU", "jax-CPU-8T", "jax-CPU-16T"),
                 "JAX-CPU": ("JAX-CPU", "JAX-CPU-8T", "JAX-CPU-16T"),
                 "frax-CPU": ("frax-CPU", "frax-CPU-8T", "frax-CPU-16T"),
                 "Bard-CPU": ("Bard-CPU", "Bard-CPU-8T", "Bard-CPU-16T")}
# The Python/PyTorch/JAX overhead surfaces: (block, title, [(Python backend, C++ backend)]).
OVERHEAD_SURFACES = [
    ("bindings-cpu", "Python bindings, CPU",
     [("Python-CPU", "CPU"), ("Python-SIMD", "SIMD")]),
    ("torch-cpu", "PyTorch, CPU", [("torch-CPU", "SIMD")]),
    ("jax-cpu", "JAX, CPU", [("jax-CPU", "SIMD")]),
    ("bindings-cuda", "Python bindings, CUDA",
     [("Python-CUDA-f32", "CUDA-f32"), ("Python-CUDA-f64", "CUDA-f64")]),
    ("torch-cuda", "PyTorch, CUDA", [("torch-CUDA-f32", "CUDA-f32"), ("torch-CUDA-f64", "CUDA-f64")]),
    ("jax-cuda", "JAX, CUDA", [("jax-CUDA-f32", "CUDA-f32"), ("jax-CUDA-f64", "CUDA-f64")]),
]
OVERHEAD_BATCHES = (1, 16, 128, 1024)
SCALING_MODEL = "g1-floating"
SNAPSHOT_MODEL = "g1-floating"
# Relative checksum tolerance by precision.
CHECKSUM_TOLERANCE = {"double": 1e-6, "float": 5e-3}


def nominal_pose(model):
    return "standing" if model.startswith("go2") else "neutral"


# ---------------------------------------------------------------------------- parsing
def rep_directories(root):
    reps = sorted(glob.glob(os.path.join(root, "rep*")),
                  key=lambda p: int(re.sub(r"\D", "", os.path.basename(p)) or 0))
    if not reps:
        sys.exit(f"no rep*/ directories in {root}")
    return reps


class Store:
    """Every measured value: {(family, model, pose, backend, robots, algorithm, mode):
    [(ns per robot, ns per batch), one per repetition]}; problem cells that ran out of device
    memory are in `oom`."""

    def __init__(self):
        self.values = collections.defaultdict(list)
        self.oom = set()
        self.mismatches = []
        self.reps = {}

    def read(self, root, name, checksums=False):
        reps = rep_directories(root)
        self.reps[name] = len(reps)
        for rep in reps:
            seen = {}
            sums = collections.defaultdict(list)
            for path in sorted(glob.glob(os.path.join(rep, "*.csv"))):
                with open(path, newline="") as handle:
                    for row in csv.DictReader(handle):
                        # A process that was stopped leaves a truncated last line.
                        if None in row.values() or not row.get("robots"):
                            continue
                        backend = row["backend"]
                        if (row["precision"] == "float" and "CUDA" not in backend
                                and row["family"] != "overhead"):
                            backend += "-f32"
                        key = (row["family"], row["model"], row["pose"], backend,
                               int(row["robots"]), row["algorithm"], row["mode"])
                        if row["mode"] == "oom":
                            self.oom.add(key[:6])
                            continue
                        if not row["ns_per_robot"]:
                            continue
                        seen[key] = (float(row["ns_per_robot"]), float(row["ns_per_batch"]))
                        if checksums and row.get("checksum"):
                            group = (row["model"], row["pose"], row["precision"],
                                     row["scenario"], row["algorithm"])
                            sums[group].append((f"{backend}@{row['robots']}", row["mode"],
                                                float(row["checksum"])))
            for key, value in seen.items():
                self.values[key].append(value)
            self.mismatches += check_checksums(os.path.basename(rep), sums)


def check_checksums(rep, checksums):
    """Every row of one algorithm must report the same checksum on every backend."""
    mismatches = []
    for (model, pose, precision, scenario, algorithm), rows in checksums.items():
        tolerance = CHECKSUM_TOLERANCE[precision]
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


OTHER_LIBRARY_PREFIXES = ("Bard", "GRiD", "Pinocchio", "frax")


class Cells:
    """Medians of a Store. Families: the C++ and cross-library rows share their algorithm
    names, so an algorithm cell is looked up in whichever family holds it."""

    def __init__(self, store, base_csv=None):
        self.store = store
        self.stats = {k: summarize([v[0] for v in vs]) for k, vs in store.values.items()}
        self.batch = {k: statistics.median([v[1] for v in vs]) for k, vs in store.values.items()}
        if base_csv:
            with open(base_csv, newline="") as handle:
                for row in csv.DictReader(handle):
                    backend = row["backend"]
                    if not backend.startswith(OTHER_LIBRARY_PREFIXES):
                        continue
                    key = (row["family"], row["model"], row["pose"], backend,
                           int(row["robots"]), row["algorithm"], row["mode"])
                    if key in self.stats:
                        continue
                    self.stats[key] = {
                        "n": int(row["n"]),
                        "min": float(row["min"]),
                        "p10": float(row["p10"]),
                        "p25": float(row["p25"]),
                        "median": float(row["median"]),
                        "p75": float(row["p75"]),
                        "p90": float(row["p90"]),
                        "max": float(row["max"]),
                    }
                    self.batch[key] = float(row["median_ns_per_batch"])
        index = {}
        for key in self.stats:
            index.setdefault(key[1:], key[0])
        self.family_of = index

    def get(self, model, pose, backend, robots, algorithm, mode="compute"):
        """ns per robot, or None when not measured."""
        family = self.family_of.get((model, pose, backend, robots, algorithm, mode))
        if family is None:
            return None
        return self.stats[(family, model, pose, backend, robots, algorithm, mode)]["median"]

    def algo(self, model, pose, backend, robots, algorithm, mode="compute"):
        """An algorithm table's cell: single-robot backends at one robot."""
        robots = 1 if backend in SINGLE_ROBOT else robots
        return self.get(model, pose, backend, robots, algorithm, mode)

    def problem(self, model, backend, robots, problem, mode="compute"):
        """ms per whole batch, None when not measured, "OOM" when it ran out of memory."""
        key = ("problems", model, "random", backend, robots, problem, mode)
        if key in self.batch:
            return self.batch[key] / 1e6
        if key[:6] in self.store.oom:
            return "OOM"
        return None

    def overhead(self, model, pose, backend, robots, algorithm):
        """ns per call of a Python row (prefers dedicated overhead CSV, falls back to the
        cross-library CSV when Articulus Python/PyTorch rows were measured once there)."""
        key = ("overhead", model, pose, backend, robots, algorithm, "compute")
        value = self.batch.get(key)
        if value is not None:
            return value
        family = self.family_of.get((model, pose, backend, robots, algorithm, "compute"))
        if family is None:
            return None
        return self.batch.get((family, model, pose, backend, robots, algorithm, "compute"))

    def cpp_batch(self, model, pose, backend, robots, algorithm):
        """ns per call of a C++ row."""
        value = self.get(model, pose, backend, robots, algorithm)
        return None if value is None else value * robots

    def best(self, model, pose, backend, robots, algorithm):
        """The fastest thread count of a CPU backend (None if none was measured)."""
        values = [self.algo(model, pose, b, robots, algorithm) for b in THREAD_COUNTS[backend]]
        values = [v for v in values if v is not None]
        return min(values) if values else None

    def robots_measured(self, backends, algorithm, family=None):
        return sorted({k[4] for k in self.stats if k[3] in backends and k[5] == algorithm
                       and (family is None or k[0] == family)})


# ---------------------------------------------------------------------------- formatting
def fmt(value):
    """ns with three significant digits (no exponent), '-' when missing."""
    if value is None or value != value:
        return "-"
    if isinstance(value, str):
        return value
    if value < 10:
        return f"{value:.2f}"
    if value < 100:
        return f"{value:.1f}"
    return f"{value:,.0f}"


def fmt_ms(value):
    if value is None:
        return "-"
    if isinstance(value, str):
        return value
    return f"{value:.3g}" if value < 1000 else f"{value:,.0f}"


def markdown_table(first, header, rows):
    """rows: [(label, [cell, ...])] -> markdown lines."""
    return ([f"| {first} | " + " | ".join(header) + " |", "|---|" + "---:|" * len(header)]
            + [f"| {label} | " + " | ".join(cells) + " |" for label, cells in rows])


def indent(lines, levels=1):
    pad = "    " * levels
    return [pad + line if line else "" for line in lines]


def grid(cells_of, models, columns, formatter, first="Model"):
    """A model x column table, keeping only the columns with a cell; [] when there is none."""
    values = {(m, b): cells_of(m, b) for m, _ in models for b, _ in columns}
    present = [(b, h) for b, h in columns if any(values[(m, b)] is not None for m, _ in models)]
    shown = [(m, label) for m, label in models
             if any(values[(m, b)] is not None for b, _ in present)]
    if not present or not shown:
        return []
    return markdown_table(first, [h for _, h in present],
                          [(label, [formatter(values[(m, b)]) for b, _ in present])
                           for m, label in shown])


def batch_tabs(tables_at, sweep, batches=BATCHES):
    """Content tabs: one per batch size (the tables `tables_at(robots)` returns), then the
    sweep tab."""
    lines = []
    for robots in batches:
        content = tables_at(robots)
        if not content:
            continue
        label = "1 robot" if robots == 1 else f"{robots:,} robots"
        lines += [f'=== "{label}"', ""] + indent(content) + [""]
    if sweep:
        lines += ['=== "Batch sweep"', ""] + indent(sweep) + [""]
    return lines[:-1] if lines and lines[-1] == "" else lines


def collapsible(title, content, levels=0):
    if not content:
        return []
    return indent([f'??? note "{title}"', ""] + indent(content) + [""], levels)


# ---------------------------------------------------------------------------- algorithms
def algorithm_block(cells, row):
    def tables_at(robots):
        def table(pose, columns, mode):
            return grid(lambda m, b: cells.algo(m, pose(m), b, robots, row, mode), MODELS,
                        columns, fmt)

        cpu = table(nominal_pose, CPU_COLUMNS, "compute")
        gpu = table(nominal_pose, GPU_COLUMNS, "compute")
        gpu_e2e = table(nominal_pose, GPU_COLUMNS, "end-to-end")
        random = (lambda m: "random")
        random_cpu = table(random, CPU_COLUMNS, "compute")
        random_gpu = table(random, GPU_COLUMNS, "compute")
        lines = []
        if cpu:
            lines += ["CPU, double, ns per robot:", ""] + cpu + [""]
        if gpu:
            lines += ["GPU, compute, ns per robot:", ""] + gpu + [""]
        lines += collapsible("GPU end-to-end (host inputs and outputs), ns per robot", gpu_e2e)
        random_tables = []
        if random_cpu:
            random_tables += ["CPU:", ""] + random_cpu + [""]
        if random_gpu:
            random_tables += ["GPU, compute:", ""] + random_gpu
        lines += collapsible("A random configuration, ns per robot", random_tables)
        return lines

    sweep = []
    backends = [b for b, _ in CPU_COLUMNS + GPU_COLUMNS if b not in SINGLE_ROBOT]
    for model, label in MODELS:
        pose = nominal_pose(model)
        robots = sorted({k[4] for k in cells.stats if k[1] == model and k[5] == row
                         and k[3] in backends})
        columns = [(b, h) for b, h in CPU_COLUMNS + GPU_COLUMNS
                   if b in backends and any(cells.get(model, pose, b, n, row) is not None
                                            for n in robots)]
        if not columns:
            continue
        table = markdown_table("Robots", [h for _, h in columns],
                               [(f"{n:,}", [fmt(cells.get(model, pose, b, n, row))
                                            for b, _ in columns]) for n in robots])
        sweep += collapsible(f"{label}, ns per robot (compute)", table)
    return batch_tabs(tables_at, sweep)


# ---------------------------------------------------------------------------- problems
def problem_block(cells, problem):
    models = PROBLEM_MODELS if problem != "sim_contacts" else PROBLEM_MODELS[1:]

    def tables_at(robots):
        def table(columns, mode):
            return grid(lambda m, b: cells.problem(m, b, robots, problem, mode), models,
                        columns, fmt_ms)

        cpu, gpu = table(PROBLEM_CPU_COLUMNS, "compute"), table(PROBLEM_GPU_COLUMNS, "compute")
        lines = []
        if cpu:
            lines += ["CPU, double, ms per batch:", ""] + cpu + [""]
        if gpu:
            lines += ["GPU, compute (inputs and results on the device), ms per batch:", ""] \
                + gpu + [""]
        lines += collapsible("GPU end-to-end (host inputs and outputs), ms per batch",
                             table(PROBLEM_GPU_COLUMNS, "end-to-end"))
        return lines

    sweep = []
    columns_all = PROBLEM_CPU_COLUMNS + PROBLEM_GPU_COLUMNS
    for model, label in models:
        robots = sorted({k[4] for k in cells.stats if k[0] == "problems" and k[1] == model
                         and k[5] == problem})
        columns = [(b, h) for b, h in columns_all
                   if any(cells.problem(model, b, n, problem) is not None for n in robots)]
        if not columns:
            continue
        table = markdown_table("Robots", [h for _, h in columns],
                               [(f"{n:,}", [fmt_ms(cells.problem(model, b, n, problem))
                                            for b, _ in columns]) for n in robots])
        sweep += collapsible(f"{label}, ms per batch (compute)", table)
    return batch_tabs(tables_at, sweep)


# ---------------------------------------------------------------------------- overhead
def overhead_block(cells, surfaces):
    """Tabs per model: a table per Python backend, rows the C++ rows, columns the batch sizes,
    each cell the Python time per call and its excess over the C++ row of the same run (on
    CUDA also relative: the GPU's own time varies by a few percent between calls there)."""
    lines = []
    for model, label in MODELS:
        pose = nominal_pose(model)
        content = []
        for python, cpp in surfaces:
            relative = "CUDA" in cpp
            batches = [n for n in OVERHEAD_BATCHES
                       if any(cells.overhead(model, pose, python, n, r) is not None for r in ROWS)]
            rows = []
            for row in ROWS:
                cells_ = []
                for n in batches:
                    value = cells.overhead(model, pose, python, n, row)
                    reference = cells.cpp_batch(model, pose, cpp, n, row)
                    if value is None:
                        cells_.append("-")
                    elif reference is None:
                        cells_.append(f"{value / 1e3:.1f}")
                    elif relative:
                        cells_.append(f"{(value - reference) / 1e3:+.1f} "
                                      f"({100 * (value - reference) / reference:+.0f}%)")
                    else:
                        cells_.append(f"{value / 1e3:.1f} ({(value - reference) / 1e3:+.1f})")
                if any(c != "-" for c in cells_):
                    rows.append((row, cells_))
            if not rows:
                continue
            what = ("excess over C++ (relative), us per call" if relative
                    else "Python time (excess over C++), us per call")
            content += [f"`{python}` against C++ `{cpp}`, {what}:", ""]
            content += markdown_table("Row", [f"{n:,}" for n in batches], rows) + [""]
        if content:
            lines += [f'=== "{label}"', ""] + indent(content)
    return lines


# ---------------------------------------------------------------------------- scaling
def sweep_table(cells, model, row):
    pose = nominal_pose(model)
    columns = [("SIMD", "SIMD 1T"), ("SIMD-8T", "SIMD 8T"), ("SIMD-16T", "SIMD 16T"),
               ("CUDA-f64", "CUDA f64"), ("CUDA-f32", "CUDA f32")]
    robots = sorted({k[4] for k in cells.stats if k[1] == model and k[5] == row
                     and k[3] in dict(columns)})
    return markdown_table("Robots", [h for _, h in columns],
                          [(f"{n}", [fmt(cells.get(model, pose, b, n, row)) for b, _ in columns])
                           for n in robots])


SPEEDUP_ROWS = ["RNEA", "ABA", "CRBA", "Minv", "RNEA-deriv", "ABA-deriv", "RNEA-jvp", "ABA-jvp",
                "RNEA-vjp", "ABA-vjp", "Constrained-ABA", "Constrained-ABA-deriv", "AG", "CMM",
                "Centroidal-deriv"]


def span(values):
    values = [v for v in values if v is not None and v == v]
    return f"{min(values):.2f}x - {max(values):.2f}x" if values else "-"


def speedup_ranges(cells):
    """Speed-ups per robot (compute), min-max over the model variants: P = Pinocchio / Articulus
    CPU on one robot and one thread each; the batched backends against the best Pinocchio and
    the best Articulus CPU, each on its fastest of 1, 8 and 16 threads over the same batch."""
    lines = ["Speed-up ranges over the model variants (nominal pose), compute, per robot. P: one "
             "robot on one thread each. The batched columns: the best Pinocchio or the best "
             "Articulus scalar CPU, each over the same batch on its fastest of 1, 8 and 16 "
             "threads, against the batched backend (SIMD on its fastest thread count).", ""]
    for robots, batched in ((128, [("SIMD", "SIMD")]),
                            (4096, [("SIMD", "SIMD"), ("CUDA-f64", "CUDA f64"),
                                    ("CUDA-f32", "CUDA f32")])):
        header = ["P: Articulus vs Pinocchio"] + [f"{h} vs best {base}" for _, h in batched
                                                  for base in ("Pinocchio", "CPU")]
        rows = []
        for row in SPEEDUP_ROWS:
            columns = [[] for _ in header]
            for model, _ in MODELS:
                pose = nominal_pose(model)
                cpu = cells.algo(model, pose, "CPU", 1, row)
                pin = cells.algo(model, pose, "Pinocchio", 1, row)
                if cpu is not None and pin is not None:
                    columns[0].append(pin / cpu)
                pin_best = cells.best(model, pose, "Pinocchio", robots, row)
                cpu_best = cells.best(model, pose, "CPU", robots, row)
                for i, (backend, _) in enumerate(batched):
                    value = (cells.best(model, pose, "SIMD", robots, row) if backend == "SIMD"
                             else cells.get(model, pose, backend, robots, row))
                    if value is None:
                        continue
                    if pin_best is not None:
                        columns[1 + 2 * i].append(pin_best / value)
                    if cpu_best is not None:
                        columns[2 + 2 * i].append(cpu_best / value)
            if any(columns):
                rows.append((row, [span(c) for c in columns]))
        lines += [f"**{robots:,} robots**", ""] + markdown_table("Row", header, rows) + [""]
    return lines[:-1]


def cuda_precision_gain(cells):
    rows = []
    for row in SPEEDUP_ROWS:
        columns = []
        for mode in ("compute", "end-to-end"):
            ratios = []
            for model, _ in MODELS:
                pose = nominal_pose(model)
                f64 = cells.get(model, pose, "CUDA-f64", 4096, row, mode)
                f32 = cells.get(model, pose, "CUDA-f32", 4096, row, mode)
                if f64 is not None and f32:
                    ratios.append(f64 / f32)
            columns.append(span(ratios))
        if any(c != "-" for c in columns):
            rows.append((row, columns))
    return markdown_table("Row (4,096 robots)", ["Compute: f64 time / f32 time",
                                                  "End-to-end: f64 time / f32 time"], rows)


# ---------------------------------------------------------------------------- headline
def headline(cells, model=SNAPSHOT_MODEL):
    """index.md: every library's fastest scheme per value row, on one model, at each batch."""
    pose = nominal_pose(model)
    libraries = [
        ("Articulus CPU (C++)", ["CPU", "SIMD", "CPU-8T", "CPU-16T", "SIMD-8T", "SIMD-16T"]),
        ("Articulus CPU (Py)", ["Python-SIMD", "Python-SIMD-8T", "Python-SIMD-16T"]),
        ("Articulus CPU (Torch)", ["torch-CPU", "torch-CPU-8T", "torch-CPU-16T"]),
        ("Articulus CPU (JAX)", ["jax-CPU", "jax-CPU-8T", "jax-CPU-16T"]),
        ("Pinocchio (C++)", list(THREAD_COUNTS["Pinocchio"])),
        ("Pinocchio (Py)", ["Pinocchio-Python", "Pinocchio-Python-8T", "Pinocchio-Python-16T"]),
        ("frax CPU", list(THREAD_COUNTS["frax-CPU"])),
        ("Bard CPU", list(THREAD_COUNTS["Bard-CPU"])),
        ("Articulus GPU (C++)", ["CUDA-f32", "CUDA-f64"]),
        ("Articulus GPU (Py)", ["Python-CUDA-f32", "Python-CUDA-f64"]),
        ("Articulus GPU (Torch)", ["torch-CUDA-f32", "torch-CUDA-f64"]),
        ("Articulus GPU (JAX)", ["jax-CUDA-f32", "jax-CUDA-f64"]),
        ("GRiD (C++)", ["GRiD-C++-CUDA-f32", "GRiD-C++-CUDA-f64"]),
        ("GRiD (Torch)", ["GRiD-CUDA-f32", "GRiD-CUDA-f64"]),
        ("frax GPU", ["frax-CUDA-f32", "frax-CUDA-f64"]),
        ("Bard GPU", ["Bard-CUDA-f32", "Bard-CUDA-f64"]),
    ]
    names = dict(CPU_COLUMNS + GPU_COLUMNS)
    headline_rows = ("RNEA", "ABA", "CRBA", "Minv", "Constrained-ABA", "AG", "RNEA-deriv",
                     "ABA-deriv", "RNEA-vjp", "ABA-vjp")
    active = [(name, backends) for name, backends in libraries
              if any(cells.algo(model, pose, b, robots, row) is not None
                     for b in backends for robots in BATCHES for row in headline_rows)]
    lines = [f"{dict(MODELS)[model]}, {pose} pose, compute: the fastest scheme of each library "
             "and surface, ns per robot (the scheme in parentheses; GPU columns in either "
             "precision).", ""]

    def tables_at(robots):
        rows = []
        for row in headline_rows:
            cells_ = []
            for _, backends in active:
                found = [(cells.algo(model, pose, b, robots, row), b) for b in backends]
                found = [(v, b) for v, b in found if v is not None]
                if not found:
                    cells_.append("-")
                    continue
                value, backend = min(found)
                cells_.append(f"{fmt(value)} ({names[backend]})")
            rows.append((row, cells_))
        return markdown_table("Row", [name for name, _ in active], rows)

    return lines + batch_tabs(tables_at, None)


# ---------------------------------------------------------------------------- variability
def variability(cells, reps):
    """The run-to-run spread, (p90 - p10) / median per cell, by backend and mode."""
    groups = collections.defaultdict(list)
    counts = collections.defaultdict(set)
    for key, s in cells.stats.items():
        if s["n"] >= 2 and s["median"] > 0:
            groups[(key[3], key[6])].append((s["p90"] - s["p10"]) / s["median"])
            counts[(key[3], key[6])].add(s["n"])
    lines = ["Spread of a cell = (p90 - p10) / median over the repetitions (processes) that "
             f"measured it ({', '.join(f'{n} {name}' for name, n in reps.items())} repetition "
             "directories; Reps is how many measured each backend's cells). Every batch size "
             "counts as its own cell.", "",
             "| Backend | Mode | Reps | Cells | Median spread | p90 of spread | Worst spread |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for (backend, mode), xs in sorted(groups.items()):
        n = "/".join(str(n) for n in sorted(counts[(backend, mode)]))
        lines.append(f"| {backend} | {mode} | {n} | {len(xs)} | "
                     f"{statistics.median(xs) * 100:.1f}% | {percentile(xs, 90) * 100:.1f}% | "
                     f"{max(xs) * 100:.1f}% |")
    if len(lines) == 4:
        lines.append("| (one repetition: no spread) | | | | | | |")
    return lines


# ---------------------------------------------------------------------------- LaTeX
TEX_HEADER = "% Generated by scripts/benchmarks/make_tables.py; do not edit by hand."
TEX_ROWS = [("RNEA", "RNEA"), ("ABA", "ABA"), ("CRBA", "CRBA"), ("Minv", "Mass-matrix inverse"),
            ("Constrained-ABA", "Constrained ABA"), ("AG", "Centroidal map")]


def tex_number(value):
    return "--" if value is None else f"{value:.2f}"


def write_teaser(path, cells, reps):
    model, robots = SNAPSHOT_MODEL, 4096
    pose = nominal_pose(model)
    lines = [TEX_HEADER, r"\begin{center}", r"\small", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{Pinocchio} & \multicolumn{2}{c}{Articulus CPU} & SIMD"
             r" & \multicolumn{2}{c}{CUDA}\\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-6}\cmidrule(l){7-8}",
             r"Operation (ns/robot) & 1T & best & 1T & best & best & f64 & f32\\", r"\midrule"]
    for row, label in TEX_ROWS:
        values = [cells.algo(model, pose, "Pinocchio", 1, row),
                  cells.best(model, pose, "Pinocchio", robots, row),
                  cells.algo(model, pose, "CPU", 1, row),
                  cells.best(model, pose, "CPU", robots, row),
                  cells.best(model, pose, "SIMD", robots, row),
                  cells.get(model, pose, "CUDA-f64", robots, row),
                  cells.get(model, pose, "CUDA-f32", robots, row)]
        lines.append(f"{label} & " + " & ".join(tex_number(v) for v in values) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}", "",
              rf"{dict(MODELS)[model]}, {pose} pose, compute only. ``best'' is the fastest of",
              r"1, 8 and 16 threads, the scalar algorithms looped over the batch with one robot",
              rf"per call; the batched and threaded columns are per robot at {robots} robots, the",
              r"1T columns one robot. Every value is the median of the repetitions"
              rf" (up to {max(reps.values())}).", ""]
    lines += pinocchio_table(cells)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as handle:
        handle.write("\n".join(lines) + "\n")
    write_macros(os.path.join(os.path.dirname(path), "benchmark_figures.tex"), cells)


def pinocchio_ratios(cells, row):
    """{model: Pinocchio time / Articulus CPU time} (one robot, one thread; above 1 means
    Articulus is faster)."""
    ratios = {}
    for model, _ in MODELS:
        pose = nominal_pose(model)
        pin, cpu = (cells.algo(model, pose, b, 1, row) for b in ("Pinocchio", "CPU"))
        if pin is not None and cpu:
            ratios[model] = pin / cpu
    return ratios


def pinocchio_table(cells):
    models = [m for m in MODELS if not m[0].endswith("-mimic")]
    rows = [("RNEA", "RNEA"), ("ABA", "ABA"), ("CRBA", "CRBA"), ("RNEA-deriv", "RNEA derivatives"),
            ("ABA-deriv", "ABA derivatives"), ("Minv", "Mass-matrix inverse"),
            ("AG", "Centroidal map"), ("Centroidal-deriv", "Centroidal derivatives")]
    lines = [r"The ratio to Pinocchio, one robot on one thread each (above $1$ means Articulus",
             r"is faster), on every model variant:", "",
             r"\begin{center}", r"\small", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}l" + "r" * len(models) + r"@{}}", r"\toprule",
             "Pinocchio / Articulus & " + " & ".join(label.replace(" (floating)", " fl.")
                                                    for _, label in models) + r"\\",
             r"\midrule"]
    for row, label in rows:
        ratios = pinocchio_ratios(cells, row)
        lines.append(f"{label} & " + " & ".join(
            f"{ratios[m]:.2f}" if m in ratios else "--" for m, _ in models) + r"\\")
    return lines + [r"\bottomrule", r"\end{tabular}", r"\end{center}"]


def write_macros(path, cells):
    """Macros for the Pinocchio figures in the guide's prose, so they cannot drift from the
    report."""
    def ratio_span(row, invert=False):
        values = list(pinocchio_ratios(cells, row).values())
        if not values:
            return "--"
        if invert:
            values = [1 / v for v in values]
        return f"{min(values):.2f}--{max(values):.2f}"

    crba = [100 * (1 - ratio) for model, ratio in pinocchio_ratios(cells, "CRBA").items()
            if model.startswith("go2")]
    macros = [("benchPinRneaDerivFaster", ratio_span("RNEA-deriv")),
              ("benchPinAbaDerivFaster", ratio_span("ABA-deriv")),
              ("benchPinMinvFaster", ratio_span("Minv")),
              ("benchPinCrbaQuadrupedBehind",
               f"{min(crba):.0f}--{max(crba):.0f}" if crba else "--")]
    with open(path, "w") as handle:
        handle.write(TEX_HEADER + "\n")
        for name, value in macros:
            handle.write(rf"\newcommand{{\{name}}}{{{value}}}" + "\n")


def write_cross_library(path, cells):
    """Ratio ranges, other library / Articulus per robot (above 1 means Articulus is faster),
    over the model variants and the poses (and the GPU precisions): CPU on one thread each
    (SIMD against frax-CPU and Bard-CPU), GPU compute in the same precision."""
    pairs = {"frax": (("frax-CPU", "SIMD"), [("frax-CUDA-f32", "CUDA-f32"),
                                            ("frax-CUDA-f64", "CUDA-f64")]),
             "Bard": (("Bard-CPU", "SIMD"), [("Bard-CUDA-f32", "CUDA-f32"),
                                            ("Bard-CUDA-f64", "CUDA-f64")]),
             "GRiD (C++)": (None, [("GRiD-C++-CUDA-f32", "CUDA-f32"),
                                   ("GRiD-C++-CUDA-f64", "CUDA-f64")]),
             "GRiD (Torch)": (None, [("GRiD-CUDA-f32", "CUDA-f32"),
                                     ("GRiD-CUDA-f64", "CUDA-f64")])}
    rows = ["RNEA", "ABA", "CRBA", "Minv", "RNEA-deriv", "ABA-deriv", "RNEA-vjp", "ABA-vjp"]
    lines = [TEX_HEADER]
    counts = {}
    for library, (cpu_pair, gpu_pairs) in pairs.items():
        columns = ([(f"CPU, {n}", [cpu_pair], n) for n in BATCHES] if cpu_pair else []) \
            + [(f"GPU, {n}", gpu_pairs, n) for n in BATCHES]
        table_rows = []
        ahead = behind = total = 0
        for row in rows:
            cells_ = []
            for _, backend_pairs, robots in columns:
                ratios = []
                for model, _ in MODELS:
                    for pose in (nominal_pose(model), "random"):
                        for other, articulus in backend_pairs:
                            a = cells.get(model, pose, articulus, robots, row)
                            o = cells.get(model, pose, other, robots, row)
                            if a and o:
                                ratios.append(o / a)
                ahead += sum(r > 1.05 for r in ratios)
                behind += sum(r < 0.95 for r in ratios)
                total += len(ratios)
                cells_.append(f"{min(ratios):.1f}--{max(ratios):.1f}" if ratios else "--")
            if any(c != "--" for c in cells_):
                table_rows.append((row.replace("-deriv", " derivatives").replace("-vjp", " VJP"),
                                   cells_))
        counts[library] = (ahead, behind, total)
        if not table_rows:
            continue
        lines += [r"\begin{center}", r"\small", r"\setlength{\tabcolsep}{4pt}",
                  r"\begin{tabular}{@{}l" + "r" * len(columns) + r"@{}}", r"\toprule",
                  f"{library} / Articulus & " + " & ".join(c[0] for c in columns) + r"\\",
                  r"\midrule"]
        lines += [f"{label} & " + " & ".join(cs) + r"\\" for label, cs in table_rows]
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}", ""]
    lines.append("Over every measured cell, Articulus is more than 5\\% faster in "
                 + "; ".join(f"{a} of the {t} {lib} cells (more than 5\\% slower in {b})"
                             for lib, (a, b, t) in counts.items() if t) + ".")
    with open(path, "w") as handle:
        handle.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------- documents
def rewrite_blocks(text, blocks, found):
    for block_id, lines in blocks.items():
        pattern = re.compile(rf"(<!-- bench:begin {re.escape(block_id)} -->\n).*?"
                             rf"(<!-- bench:end {re.escape(block_id)} -->)", re.S)
        if not pattern.search(text):
            continue
        found.add(block_id)
        text = pattern.sub(lambda m: m.group(1) + "\n".join(lines) + "\n" + m.group(2), text)
    return text


def rewrite_docs(paths, blocks):
    """Rewrite the marker blocks of every document in `paths`; a block may live in any of them."""
    found = set()
    for path in paths:
        with open(path) as handle:
            text = handle.read()
        updated = rewrite_blocks(text, blocks, found)
        if updated != text:
            with open(path, "w") as handle:
                handle.write(updated)
    for block_id in sorted(set(blocks) - found):
        print(f"warning: no marker block '{block_id}' in the documents", file=sys.stderr)


def write_csv(path, cells):
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["family", "model", "pose", "backend", "robots", "algorithm", "mode",
                         "n", "min", "p10", "p25", "median", "p75", "p90", "max",
                         "median_ns_per_batch"])
        for key in sorted(cells.stats):
            s = cells.stats[key]
            writer.writerow(list(key) + [s["n"]] + [f"{s[k]:.6g}" for k in
                                                    ("min", "p10", "p25", "median", "p75",
                                                     "p90", "max")]
                            + [f"{cells.batch[key]:.6g}"])


def build_blocks(cells):
    blocks = {}
    for row in ROWS:
        blocks[f"algo-{row}"] = algorithm_block(cells, row)
    for problem, _ in PROBLEMS:
        blocks[f"problem-{problem}"] = problem_block(cells, problem)
    for name, _, surfaces in OVERHEAD_SURFACES:
        blocks[f"overhead-{name}"] = overhead_block(cells, surfaces)
    blocks["headline"] = headline(cells)
    blocks["variability"] = variability(cells, cells.store.reps)
    return {k: v for k, v in blocks.items() if v}


def preview_document(blocks, cells):
    titles = {f"algo-{row}": f"{section}: {title} (`{row}`)"
              for section, rows in ALGORITHMS for row, title in rows}
    titles.update({f"problem-{p}": title for p, title in PROBLEMS})
    titles.update({f"overhead-{name}": title for name, title, _ in OVERHEAD_SURFACES})
    lines = ["# Benchmark preview", "",
             f"Generated by scripts/benchmarks/make_tables.py --preview from "
             f"{', '.join(f'{n} {name}' for name, n in cells.store.reps.items())} repetition "
             f"directories, {len(cells.stats)} cells. Each block is what the docs' marker of "
             "the same ID receives.", ""]
    for block_id, content in blocks.items():
        lines += [f"## {titles.get(block_id, block_id)}", "", f"<!-- bench:begin {block_id} -->"]
        lines += content + [f"<!-- bench:end {block_id} -->", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", required=True,
                        help="run_benchmarks.sh's directory (C++ rows, Python overhead rows)")
    parser.add_argument("--cross", help="run_cross_library.sh's directory")
    parser.add_argument("--problems", help="run_problems.sh's directory")
    parser.add_argument("--base-csv",
                        help="existing aggregated benchmarks_data.csv from which to preserve "
                        "non-Articulus rows (Pinocchio, frax, Bard, GRiD) when re-running only "
                        "Articulus")
    parser.add_argument("--doc", nargs="+", help="markdown documents with bench:begin/end blocks")
    parser.add_argument("--csv", help="write per-cell statistics here")
    parser.add_argument("--tex", help="write the implementation guide's teaser here (and its "
                        "benchmark_figures.tex and benchmark_cross_library.tex next to it)")
    parser.add_argument("--preview", metavar="DIR",
                        help="write DIR/benchmarks.md and DIR/benchmarks_data.csv only")
    parser.add_argument("--min-reps", type=int, default=5,
                        help="refuse fewer C++ repetitions (default 5)")
    parser.add_argument("--allow-checksum-mismatch", action="store_true")
    parser.add_argument("--check-only", action="store_true",
                        help="only cross-check the checksums")
    args = parser.parse_args()

    store = Store()
    store.read(args.results, "C++", checksums=True)
    if args.cross:
        store.read(args.cross, "cross-library")
    if args.problems:
        store.read(args.problems, "problem")
    if store.mismatches:
        print(f"{len(store.mismatches)} checksum mismatches:", file=sys.stderr)
        for line in store.mismatches[:50]:
            print("  " + line, file=sys.stderr)
        if not args.allow_checksum_mismatch:
            sys.exit("checksums disagree between backends (see above)")
    if args.check_only:
        print(f"checksums agree: {store.reps}, {len(store.values)} cells")
        return
    if store.reps["C++"] < args.min_reps and not args.preview:
        sys.exit(f"only {store.reps['C++']} C++ repetitions; medians and percentiles need at "
                 f"least {args.min_reps} (use --min-reps to override)")
    cells = Cells(store, base_csv=args.base_csv)
    blocks = build_blocks(cells)
    if args.doc:
        rewrite_docs(args.doc, blocks)
    if args.csv:
        write_csv(args.csv, cells)
    if args.tex:
        write_teaser(args.tex, cells, store.reps)
        write_cross_library(os.path.join(os.path.dirname(args.tex),
                                         "benchmark_cross_library.tex"), cells)
    if args.preview:
        os.makedirs(args.preview, exist_ok=True)
        with open(os.path.join(args.preview, "benchmarks.md"), "w") as handle:
            handle.write(preview_document(blocks, cells) + "\n")
        write_csv(os.path.join(args.preview, "benchmarks_data.csv"), cells)
        if args.tex is None:
            write_teaser(os.path.join(args.preview, "benchmark_teaser.tex"), cells, store.reps)
            write_cross_library(os.path.join(args.preview, "benchmark_cross_library.tex"), cells)
    print(f"repetitions {store.reps}, {len(cells.stats)} cells, {len(blocks)} blocks")


if __name__ == "__main__":
    main()
