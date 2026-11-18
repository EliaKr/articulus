#!/usr/bin/env python3
"""Curated benchmark figures for the docs and the paper, from a run_benchmarks.sh result directory.

    scripts/benchmarks/make_figures.py --results bench-results --out docs/benchmarks/figures \\
        [--problems ~/articulus-problems/results-2026-11-11]

Every figure is written three times: <name>-light.svg and <name>-dark.svg for the docs (a
<picture> with prefers-color-scheme picks one) and <name>.pdf (light) for the paper. The picks
(which robots, algorithms, batch sizes) are the PICKS list right below: change a line there to
swap them. Cells are medians over the repetitions, exactly as in make_tables.py.

  batch      time per complete batch (log), clustered by batch size, one panel per robot and
             algorithm; Pinocchio and the scalar CPU run the batch robot by robot on one thread,
             and a hatched cap shows what end-to-end adds to compute
  speedup    speed-up over Pinocchio per (robot, algorithm) and batch size, a heatmap per
             backend, compute and end-to-end
  products   matrix-free JVP/VJP speed-up over the dense-Jacobian route, per robot
  problems   whole problems against other libraries (their time / Articulus's), per problem,
             robot and batch size, from the problem_benchmark.py CSVs (--problems)
  problems-best  the same, the fastest other library against the fastest Articulus scheme
"""
import argparse
import collections
import csv
import glob
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_tables  # noqa: E402

# ---------------------------------------------------------------------------- picks
PICKS = {
    # Robots of figures 1 and 2 (columns of figure 1, row groups of figure 2) and their batches.
    "robots": [("Go2", "neutral"), ("G1", "neutral"), ("Talos", "neutral")],
    # Batch sizes of figures 1 and 2 (the threaded Pinocchio and CPU loops start at 16).
    "batches": [16, 64, 256, 1024, 4096],
    # Figure 1: one row of panels per (label, algorithm, Pinocchio's algorithm); bars in the order
    # of BATCH_BARS. Pinocchio has no VJP: its bars there are its dense route (the ABA
    # derivatives, then the products with the cotangent).
    "batch_algorithms": [("RNEA", "RNEA", "RNEA"), ("ABA", "ABA", "ABA"),
                         ("ABA derivatives", "ABA-deriv", "ABA-deriv"),
                         ("ABA VJP", "ABA-vjp", "ABA-deriv+matvec^T")],
    # Figure 2: (label, algorithm, Pinocchio's algorithm) row groups, one column per backend;
    # the VJPs against Pinocchio's dense route (derivatives, then the products with the cotangent).
    "speedup_algorithms": [("RNEA", "RNEA", "RNEA"), ("ABA", "ABA", "ABA"),
                           ("CRBA", "CRBA", "CRBA"), ("Minv", "Minv", "Minv"),
                           ("∇RNEA", "RNEA-deriv", "RNEA-deriv"),
                           ("∇ABA", "ABA-deriv", "ABA-deriv"),
                           ("RNEA VJP", "RNEA-vjp", "RNEA-deriv+CRBA+matvec^T"),
                           ("ABA VJP", "ABA-vjp", "ABA-deriv+matvec^T")],
    "speedup_backends": ("CPU-16T", "SIMD-16T", "CUDA-f64", "CUDA-f32"),
    # Figure 3: (label, product, dense route), one panel per backend.
    "products": [("RNEA JVP", "RNEA-jvp", "RNEA-deriv+CRBA+matvec"),
                 ("ABA JVP", "ABA-jvp", "ABA-deriv+matvec"),
                 ("RNEA VJP", "RNEA-vjp", "RNEA-deriv+CRBA+matvec^T"),
                 ("ABA VJP", "ABA-vjp", "ABA-deriv+matvec^T")],
    "products_backends": ("CPU", "SIMD-16T"),
    # Figure 4: rows = problem x robot, one panel per (other library, Articulus backend, title).
    "problems": ("sim", "sim_dr", "trajopt_fd", "trajopt_id", "bptt", "ik"),
    "problems_robots": ("go2", "g1"),
    "problems_precision": "float",
    "problems_batches": [1, 16, 64, 256, 1024, 4096],
    "problems_panels": [("GRiD-CUDA", "Articulus-CUDA", "GRiD CUDA vs Articulus CUDA"),
                        ("frax-CUDA", "Articulus-CUDA", "frax CUDA vs Articulus CUDA"),
                        ("Bard-CUDA", "Articulus-CUDA", "Bard CUDA vs Articulus CUDA"),
                        ("frax-CPU", "Articulus-CPU", "frax CPU vs Articulus CPU"),
                        ("Bard-CPU", "Articulus-CPU", "Bard CPU vs Articulus CPU")],
}

# Figure 1's bars: (backend, implementation, threads), one hue per implementation, lighter for
# fewer threads. Pinocchio and CPU with one thread run the batch robot by robot (their per-robot
# time x batch); with N threads they share it among N workers (Pinocchio-<N>T, CPU-<N>T). The
# 8-thread rows are in the tables; the figure keeps 1 and 16 threads so its labels fit.
BATCH_BARS = [("Pinocchio", "Pinocchio", 1), ("Pinocchio-16T", "Pinocchio", 16),
              ("CPU", "CPU", 1), ("CPU-16T", "CPU", 16), ("SIMD", "SIMD", 1),
              ("SIMD-16T", "SIMD", 16), ("CUDA-f64", "CUDA f64", 0), ("CUDA-f32", "CUDA f32", 0)]
# The Pinocchio backend each batched backend is compared with: the same thread count, and CUDA
# with Pinocchio's best (its fastest thread count at that batch size).
PINOCCHIO_BASELINE = {"CPU-8T": ("Pinocchio-8T",), "CPU-16T": ("Pinocchio-16T",),
                      "SIMD": ("Pinocchio",), "SIMD-8T": ("Pinocchio-8T",),
                      "SIMD-16T": ("Pinocchio-16T",),
                      "CUDA-f64": ("Pinocchio", "Pinocchio-8T", "Pinocchio-16T"),
                      "CUDA-f32": ("Pinocchio", "Pinocchio-8T", "Pinocchio-16T")}

# Heatmap colors saturate at this ratio (and its inverse).
CLIP = 100.0

ROBOTS = [("Arm", "neutral"), ("Panda", "neutral"), ("A1", "neutral"), ("Go2", "neutral"),
          ("G1", "neutral"), ("Talos", "neutral")]
DOF = {"Arm": 7, "Panda": 9, "A1": 12, "Go2": 12, "G1": 23, "Talos": 44}
LABELS = {"CPU": "CPU", "CPU-16T": "CPU 16T", "Pinocchio": "Pinocchio", "SIMD": "SIMD 1T", "SIMD-8T": "SIMD 8T",
          "SIMD-16T": "SIMD 16T", "CUDA-f64": "CUDA f64", "CUDA-f32": "CUDA f32"}
PROBLEM_TITLES = {"bptt": "BPTT", "ik": "IK", "sim": "Simulation", "sim_dr": "Sim., randomized",
                  "trajopt_fd": "Trajopt (FD)", "trajopt_id": "Trajopt (ID)"}

# ---------------------------------------------------------------------------- themes
THEMES = {
    # Default categorical palette in slot order (validated for adjacent pairs, light and dark),
    # diverging blue <-> red around a gray midpoint.
    "light": {"surface": "#fcfcfb", "text": "#0b0b0b", "muted": "#52514e", "grid": "#e6e5e1",
              "axis": "#c9c8c2", "neutral": "#f0efec", "faster": "#2a78d6", "slower": "#e34948",
              "series": ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"),
              "hues": {"SIMD": "#2a78d6", "CUDA f64": "#eb6834", "CUDA f32": "#eda100",
                       "CPU": "#1baf7a", "Pinocchio": "#8f8d87"}},
    "dark": {"surface": "#1a1a19", "text": "#f0efec", "muted": "#c3c2b7", "grid": "#2c2c2a",
             "axis": "#4a4a46", "neutral": "#383835", "faster": "#3987e5", "slower": "#e66767",
             "series": ("#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300"),
             "hues": {"SIMD": "#3987e5", "CUDA f64": "#d95926", "CUDA f32": "#c98500",
                      "CPU": "#199e70", "Pinocchio": "#85837c"}},
}


def style_axes(ax, theme, logx=True, logy=True):
    ax.set_facecolor(theme["surface"])
    if logx:
        ax.set_xscale("log", base=2 if logx == 2 else 10)
    if logy:
        ax.set_yscale("log")
    ax.grid(True, which="major", color=theme["grid"], linewidth=0.6)
    ax.grid(False, which="minor")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(theme["axis"])
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=theme["muted"], labelsize=8, width=0.6, length=3)
    ax.tick_params(which="minor", length=0)
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.xaxis.label.set_color(theme["muted"])
    ax.yaxis.label.set_color(theme["muted"])
    ax.title.set_color(theme["text"])


def new_figure(theme, width, height, ncols=1, **kwargs):
    fig, axes = plt.subplots(1, ncols, figsize=(width, height), squeeze=False, **kwargs)
    fig.patch.set_facecolor(theme["surface"])
    return fig, list(axes[0])


def compact(value, _=None):
    """Tick label: 1, 10, 100, 1K, 10K, 1M, ..."""
    for limit, suffix in ((1e9, "G"), (1e6, "M"), (1e3, "K")):
        if value >= limit:
            text = f"{value / limit:.3g}"
            return text + suffix
    return f"{value:.3g}"


def robots_label(value, _=None):
    """Batch-size tick label: 1, 4, ..., 256, 1K, 4K."""
    return f"{value / 1024:g}K" if value >= 1024 else f"{value:g}"


# ---------------------------------------------------------------------------- data
class Run:
    """Medians of a run_benchmarks.sh directory (see make_tables.parse_results)."""

    def __init__(self, results, operating_point):
        data, self.reps, self.algorithms, _ = make_tables.parse_results(results)
        self.cells = make_tables.Cells(data, operating_point)

    def get(self, row, backend, algo, mode="compute", robots=None):
        return self.cells.get(row, backend, algo, mode, robots=robots)

    def sweep(self, row, backend, algo):
        points = sorted((k[3], s["median"]) for k, s in self.cells.stats.items()
                        if k[:3] == row + (backend,) and k[4] == algo and k[5] == "compute")
        return [n for n, _ in points], [v for _, v in points]


# ---------------------------------------------------------------------------- shared
def ratio_text(ratio):
    """Heatmap cell label: 0.42x, 3.1x, 12x, 140x."""
    if ratio >= 10:
        return f"{ratio:.0f}×"
    return f"{ratio:.2f}×" if ratio < 1 else f"{ratio:.1f}×"


def mix(color, surface, amount):
    """`amount` of `color` over `surface` (both hex), as an RGB tuple."""
    a, b = matplotlib.colors.to_rgb(color), matplotlib.colors.to_rgb(surface)
    return tuple(amount * x + (1 - amount) * y for x, y in zip(a, b))


def heat_color(theme, ratio):
    """Diverging fill: blue where Articulus is faster, red where the baseline is, the neutral
    midpoint at 1x; log scale, clipped at CLIP."""
    t = max(-1.0, min(1.0, math.log(ratio) / math.log(CLIP)))
    pole = theme["faster"] if t > 0 else theme["slower"]
    return mix(pole, theme["neutral"], 0.15 + 0.85 * abs(t) ** 0.8 if abs(t) > 0.02 else 0.0)


def ink_on(theme, rgb):
    """Text color readable on a fill."""
    luminance = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    return "#0b0b0b" if luminance > 0.5 else "#f0efec"


def heatmap(ax, theme, row_labels, columns, values, title, notes=None, edges=None):
    """values[row][column] = a ratio, a marker string (e.g. 'OOM') or None ('–'); rows top to
    bottom. Optional notes[row][column]: a second, smaller line under the ratio; edges[row][column]:
    a border color drawn inside the cell."""
    import numpy as np  # noqa: PLC0415 (only the figures need it)
    image = np.zeros((len(row_labels), len(columns), 3))
    for i, row in enumerate(values):
        for j, ratio in enumerate(row):
            numeric = isinstance(ratio, float)
            image[i, j] = heat_color(theme, ratio) if numeric else matplotlib.colors.to_rgb(
                theme["surface"])
    ax.imshow(image, aspect="auto", interpolation="nearest")
    for i, row in enumerate(values):
        for j, ratio in enumerate(row):
            note = notes[i][j] if notes else None
            if isinstance(ratio, float):
                ink = ink_on(theme, tuple(image[i, j]))
                ax.text(j, i - (0.13 if note else 0), ratio_text(ratio), ha="center",
                        va="center", fontsize=7, color=ink)
                if note:
                    ax.text(j, i + 0.22, note, ha="center", va="center", fontsize=5.5, color=ink)
            else:
                ax.text(j, i, ratio or "–", ha="center", va="center", fontsize=7,
                        color=theme["muted"])
            edge = edges[i][j] if edges else None
            if edge:
                ax.add_patch(matplotlib.patches.Rectangle((j - 0.44, i - 0.40), 0.88, 0.80,
                                                          fill=False, edgecolor=edge,
                                                          linewidth=1.8))
    ax.set_xticks(range(len(columns)))
    ax.set_xticklabels([robots_label(c) for c in columns], fontsize=7.5, color=theme["text"])
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=7.5, color=theme["text"])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Robots per batch", fontsize=8, color=theme["muted"])
    ax.set_title(title, fontsize=8.5, color=theme["text"], pad=6)


def heat_footer(fig, theme, baseline, extra=""):
    fig.text(0.5, 0.012, f"{baseline} / Articulus.  Blue: Articulus faster; red: {baseline} "
             f"faster; gray: 1×.  Colors clipped at {CLIP:g}×."
             + (f"\n{extra}" if extra else ""), ha="center", va="bottom", fontsize=7,
             color=theme["muted"])


# ---------------------------------------------------------------------------- figure 1
def pinocchio_per_robot(run, row, backend, algo, robots):
    """Pinocchio's ns per robot for `backend`'s comparison (PINOCCHIO_BASELINE): the fastest of
    the measured candidates, or None."""
    values = []
    for candidate in PINOCCHIO_BASELINE.get(backend, ()):
        single = candidate in make_tables.SINGLE_ROBOT
        value = run.get(row, candidate, algo, robots=None if single else robots)
        if value:
            values.append(value)
    return min(values) if values else None


def bar_color(theme, implementation, threads):
    """The implementation's hue, lighter (toward the surface) for fewer threads."""
    base = theme["hues"][implementation]
    amount = {1: 0.45, 8: 0.72}.get(threads, 1.0)
    return mix(base, theme["surface"], amount)


def figure_batch(run, theme):
    """Time per complete batch (log scale), clustered by batch size, one panel per robot and
    algorithm; the hatched cap is what end-to-end adds to compute, and each SIMD/CUDA bar is
    labelled with its speed-up over Pinocchio (PINOCCHIO_BASELINE)."""
    algorithms, robots, batches = PICKS["batch_algorithms"], PICKS["robots"], PICKS["batches"]
    bars = [b for b in BATCH_BARS
            if any(run.get(r, b[0], a, robots=None if b[0] in make_tables.SINGLE_ROBOT else n)
                   for r in robots for _, a, _ in algorithms for n in batches)]
    height = 2.9 * len(algorithms) + 0.95
    fig, grid = plt.subplots(len(algorithms), len(robots), squeeze=False,
                             figsize=(6.0 * len(robots) + 0.6, height))
    fig.patch.set_facecolor(theme["surface"])
    fig.subplots_adjust(left=0.04, right=0.995, top=1 - 0.7 / height, bottom=0.8 / height,
                        wspace=0.12, hspace=0.42)
    width = 0.86 / len(bars)
    for r, (label, algo, pin_algo) in enumerate(algorithms):
        for c, row in enumerate(robots):
            ax = grid[r][c]
            style_axes(ax, theme, logx=False, logy=True)
            ax.grid(False, axis="x")
            tops = []
            group_tops = {}
            bottom = None
            for k, (backend, implementation, threads) in enumerate(bars):
                single = backend in make_tables.SINGLE_ROBOT
                color = bar_color(theme, implementation, threads)
                own = pin_algo if implementation == "Pinocchio" else algo
                for g, n in enumerate(batches):
                    compute = run.get(row, backend, own, robots=None if single else n)
                    if compute is None:
                        continue
                    end = run.get(row, backend, own, "end-to-end", robots=None if single else n)
                    x = g + (k - (len(bars) - 1) / 2) * width
                    base = compute * n / 1e3
                    ax.bar(x, base, width * 0.92, color=color, linewidth=0)
                    bottom = base if bottom is None else min(bottom, base)
                    top = base
                    if end is not None and end > compute * 1.02:
                        ax.bar(x, (end - compute) * n / 1e3, width * 0.92, bottom=base,
                               color=theme["surface"], edgecolor=theme["muted"], hatch="////",
                               linewidth=0.4)
                        top = end * n / 1e3
                    group_tops[g] = max(group_tops.get(g, 0.0), top)
                    # Labels on the SIMD and CUDA bars only (the CPU loops are in figure 2).
                    labelled = implementation != "CPU"
                    pin = labelled and pinocchio_per_robot(run, row, backend, pin_algo, n)
                    if pin:
                        ratio = pin / compute
                        cuda = backend.startswith("CUDA")
                        tops.append((g, x, "<1×" if cuda and ratio < 1 else f"{ratio:.2g}×"))
            ax.set_xticks(range(len(batches)))
            ax.set_xticklabels([robots_label(n) for n in batches], fontsize=7.5)
            ax.set_xlim(-0.5, len(batches) - 0.5)
            # Bars start at 0, so the log autoscale floor can sit above the shortest bar.
            high = ax.get_ylim()[1]
            ax.set_ylim(bottom / 2 if bottom else ax.get_ylim()[0], high * 12)
            # Every label of a group in one row above its tallest bar.
            for g, x, text in tops:
                ax.text(x, group_tops[g] * 1.25, text, rotation=90, ha="center", va="bottom",
                        fontsize=7, color=theme["text"])
            ax.yaxis.set_major_formatter(plt.FuncFormatter(compact))
            ax.set_title(f"{row[0]} · {label}", fontsize=9, pad=5)
            if c == 0:
                ax.set_ylabel("µs per batch (log scale)", fontsize=8)
            if r == len(algorithms) - 1:
                ax.set_xlabel("Robots per batch", fontsize=8)
    handles = []
    for backend, implementation, threads in bars:
        text = implementation if threads == 0 else f"{implementation} {threads}T"
        if backend in make_tables.SINGLE_ROBOT:
            text += " (robot by robot)"
        handles.append(matplotlib.patches.Patch(color=bar_color(theme, implementation, threads),
                                                label=text))
    handles.append(matplotlib.patches.Patch(facecolor=theme["surface"], edgecolor=theme["muted"],
                                            hatch="////", linewidth=0.4,
                                            label="end-to-end extra (copies, transfers)"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=9,
               frameon=False, fontsize=7.5, labelcolor=theme["text"])
    fig.text(0.5, 0.008, "Log-scale time axis. Labels: speed-up over Pinocchio of the SIMD bars "
             "(Pinocchio with the same threads) and of the CUDA bars (Pinocchio's fastest thread "
             "count, \"<1×\" where CUDA is slower), compute only. ABA VJP: Pinocchio bars are its "
             "ABA derivatives followed by the products with the cotangent.", ha="center", va="bottom",
             fontsize=8, color=theme["muted"])
    return fig


# ---------------------------------------------------------------------------- figure 2
def figure_speedup(run, theme):
    """Speed-up over Pinocchio per (robot, algorithm) row and batch size, Pinocchio running the
    batch on as many threads as the backend (CUDA: Pinocchio's fastest thread count, see
    PINOCCHIO_BASELINE); compute (top) and end-to-end (bottom), one column per backend."""
    algorithms, robots = PICKS["speedup_algorithms"], PICKS["robots"]
    batches = PICKS["batches"]
    backends = PICKS["speedup_backends"]
    rows = [(row, label, algo, pin_algo) for label, algo, pin_algo in algorithms
            for row in robots if run.get(row, "Pinocchio", pin_algo)]
    # The products are timed compute only: the end-to-end half keeps the rows that have it.
    modes = [("compute", rows),
             ("end-to-end", [r for r in rows if any(run.get(r[0], b, r[2], "end-to-end", robots=n)
                                                    for b in backends for n in batches)])]
    height = 0.22 * (len(modes[0][1]) + len(modes[1][1])) + 1.4
    fig, grid = plt.subplots(2, len(backends), squeeze=False, figsize=(3.3 * len(backends) + 1.2,
                                                                         height),
                             gridspec_kw={"height_ratios": [len(m[1]) for m in modes]})
    fig.patch.set_facecolor(theme["surface"])
    fig.subplots_adjust(left=0.16, right=0.99, top=1 - 0.45 / height, bottom=0.95 / height,
                        wspace=0.08, hspace=0.75 / (height / 2))
    for m, (mode, mode_rows) in enumerate(modes):
        for c, backend in enumerate(backends):
            values = []
            for row, _, algo, pin_algo in mode_rows:
                line = []
                for n in batches:
                    pin = pinocchio_per_robot(run, row, backend, pin_algo, n)
                    value = run.get(row, backend, algo, mode, robots=n)
                    if value is None and backend.startswith("CPU-"):
                        # The threaded loops already write every robot into a batch array.
                        value = run.get(row, backend, algo, robots=n)
                    line.append(pin / value if pin and value else None)
                values.append(line)
            ax = grid[m][c]
            what = "compute" if mode == "compute" else "end-to-end (with copies / transfers)"
            heatmap(ax, theme, [f"{row[0]} · {label}" for row, label, _, _ in mode_rows], batches,
                    values, f"{LABELS[backend]}, {what}")
            if c:
                ax.set_yticklabels([])
    heat_footer(fig, theme, "Pinocchio",
                "Pinocchio runs the batch on as many threads as the CPU and SIMD columns (one robot "
                "per call, a pool of workers); the CUDA columns against Pinocchio's fastest thread "
                "count.\nCPU 16T: Articulus's scalar algorithms over the batch the same way (no "
                "SIMD); they write a batch array, so compute and end-to-end are the same. VJP rows: "
                "against Pinocchio's derivatives followed by the products with the cotangent, "
                "compute only.")
    return fig


# ---------------------------------------------------------------------------- figure 3
def figure_products(run, theme):
    """Matrix-free JVP/VJP over the dense-Jacobian route, per robot, one panel per backend."""
    products, backends = PICKS["products"], PICKS["products_backends"]
    width = 2.9 * len(backends) + 1.2
    fig, axes = new_figure(theme, width, 2.9, len(backends))
    fig.subplots_adjust(left=1.15 / width, right=0.99, top=0.86, bottom=0.24, wspace=0.06)
    for c, (ax, backend) in enumerate(zip(axes, backends)):
        values = []
        for r in ROBOTS:
            line = []
            for _, product, dense in products:
                p, d = run.get(r, backend, product), run.get(r, backend, dense)
                line.append(d / p if p and d else None)
            values.append(line)
        where = "" if backend in make_tables.SINGLE_ROBOT else f", {run.cells.operating_point} robots"
        heatmap(ax, theme, [f"{r[0]} ({DOF[r[0]]} DoF)" for r in ROBOTS], [0] * len(products),
                values, f"{LABELS[backend]}{where}")
        ax.set_xticklabels([p[0] for p in products], fontsize=7.5, rotation=0)
        ax.set_xlabel("")
        if c:
            ax.set_yticklabels([])
    heat_footer(fig, theme, "Dense", "Dense: the dense Jacobian(s) + a matrix-vector product.")
    return fig


# ---------------------------------------------------------------------------- figure 4
def figure_problems(directory, theme):
    """Whole problems: another library's time per batch over Articulus's, per problem, robot and
    batch size, one panel per library (end-to-end on both sides)."""
    times, oom = read_problems(directory)
    precision, batches = PICKS["problems_precision"], PICKS["problems_batches"]
    rows = [(problem, model) for problem in PICKS["problems"] for model in PICKS["problems_robots"]]
    panels = [p for p in PICKS["problems_panels"]
              if any(times.get((pr, mo, precision, p[0], "end-to-end")) for pr, mo in rows)]

    def cell(problem, model, other, ours, n):
        first_oom = min((k[4] for k in oom if k[:4] == (problem, model, precision, other)),
                        default=None)
        if first_oom is not None and n >= first_oom:
            return "OOM"
        theirs = times.get((problem, model, precision, other, "end-to-end"), {})
        mine = times.get((problem, model, precision, ours, "end-to-end"), {})
        return theirs[n] / mine[n] if n in theirs and n in mine else None

    rows = [r for r in rows if any(cell(*r, o, a, n) is not None
                                   for o, a, _ in panels for n in batches)]
    width = 2.25 * len(panels) + 1.5
    height = 0.24 * len(rows) + 1.5
    fig, axes = new_figure(theme, width, height, len(panels))
    fig.subplots_adjust(left=1.35 / width, right=0.995, top=1 - 0.5 / height,
                        bottom=0.85 / height, wspace=0.06)
    for c, (ax, (other, ours, label)) in enumerate(zip(axes, panels)):
        values = [[cell(problem, model, other, ours, n) for n in batches]
                  for problem, model in rows]
        heatmap(ax, theme, [f"{PROBLEM_TITLES.get(p, p)} · {m.upper() if m == 'g1' else m.capitalize()}"
                            for p, m in rows], batches, values, label)
        if c:
            ax.set_yticklabels([])
    heat_footer(fig, theme, "Other library",
                f"{precision}, end-to-end on both sides; OOM: the other library ran out of memory.")
    return fig



# ---------------------------------------------------------------------------- figure 5
# Which Articulus scheme a problem backend is: the CPU rows run on articulus.batch (SIMD, one
# thread), natively or through articulus.torch.
SCHEMES = {"Articulus-CPU": "SIMD", "Articulus torch-CPU": "SIMD", "Articulus-CUDA": "CUDA"}
SCHEME_EDGES = {"CPU": "#1baf7a", "SIMD": "#8a4fd8", "CUDA": "#eda100"}


def figure_problems_best(directory, theme):
    """Whole problems, best against best: per problem, robot and batch size, the fastest other
    library over the fastest Articulus scheme (every backend and timing mode of each side), the
    cell border naming the Articulus scheme and the note the other library."""
    times, _ = read_problems(directory)
    precision, batches = PICKS["problems_precision"], PICKS["problems_batches"]
    rows = [(problem, model) for problem in PICKS["problems"] for model in PICKS["problems_robots"]]

    def fastest(problem, model, n, ours):
        best = None
        for (pr, mo, pc, backend, _), cells in times.items():
            if (pr, mo, pc) != (problem, model, precision) or n not in cells:
                continue
            if (backend.startswith("Articulus")) == ours and (best is None or cells[n] < best[0]):
                best = (cells[n], backend)
        return best

    values, notes, edges, kept = [], [], [], []
    for problem, model in rows:
        line, note, edge = [], [], []
        for n in batches:
            mine, theirs = fastest(problem, model, n, True), fastest(problem, model, n, False)
            if not (mine and theirs):
                line.append(None), note.append(None), edge.append(None)
                continue
            line.append(theirs[0] / mine[0])
            note.append(theirs[1].replace("-", " "))
            edge.append(SCHEME_EDGES[SCHEMES[mine[1]]])
        if any(v is not None for v in line):
            values.append(line), notes.append(note), edges.append(edge)
            kept.append((problem, model))
    height = 0.36 * len(kept) + 1.7
    width = 7.6
    fig, axes = new_figure(theme, width, height)
    fig.subplots_adjust(left=1.45 / width, right=0.98, top=1 - 0.75 / height, bottom=0.9 / height)
    heatmap(axes[0], theme, [f"{PROBLEM_TITLES.get(p, p)} · {m.upper() if m == 'g1' else m.capitalize()}"
                             for p, m in kept], batches, values,
            "Fastest other library vs fastest Articulus", notes, edges)
    used = sorted({SCHEMES[b] for b in SCHEMES}, key=list(SCHEME_EDGES).index)
    handles = [matplotlib.patches.Patch(facecolor=theme["surface"], edgecolor=SCHEME_EDGES[k],
                                        linewidth=1.8, label=f"Articulus {k}") for k in used]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.05 / height),
               ncol=len(handles), frameon=False, fontsize=7.5, labelcolor=theme["text"])
    heat_footer(fig, theme, "Other library",
                f"{precision}; each side's fastest backend and timing mode (end-to-end, "
                "device-resident, CUDA graph).\nBorder: Articulus's fastest scheme; small line: "
                "the fastest other library.")
    return fig


# ---------------------------------------------------------------------------- problems data
def read_problems(directory):
    """{(problem, model, precision, backend, mode): {robots: ms per batch}} and the OOM set."""
    times = collections.defaultdict(dict)
    oom = set()
    for path in sorted(glob.glob(os.path.join(directory, "*.csv"))):
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle):
                if row["family"] != "problems":
                    continue
                key = (row["algorithm"], row["model"], row["precision"], row["backend"])
                if row["mode"] == "oom":
                    oom.add(key + (int(row["robots"]),))
                    continue
                times[key + (row["mode"],)][int(row["robots"])] = float(row["ns_per_batch"]) / 1e6
    return times, oom


# ---------------------------------------------------------------------------- main
FIGURES = [("batch", figure_batch), ("speedup", figure_speedup), ("products", figure_products)]


def save(fig, out, name, theme_name, png):
    """<name>-<theme>.svg, the light one also as <name>.pdf, and PNG previews with --png."""
    face = fig.get_facecolor()
    fig.savefig(os.path.join(out, f"{name}-{theme_name}.svg"), facecolor=face)
    if theme_name == "light":
        fig.savefig(os.path.join(out, f"{name}.pdf"), facecolor=face)
    if png:
        fig.savefig(os.path.join(out, f"{name}-{theme_name}.png"), dpi=150, facecolor=face)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", help="directory written by run_benchmarks.sh")
    parser.add_argument("--problems", help="directory of problem_benchmark.py CSVs (figure 5)")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--operating-point", type=int, default=make_tables.OPERATING_POINT)
    parser.add_argument("--only", help="comma-separated figure names")
    parser.add_argument("--png", action="store_true", help="also write PNG previews")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none",
                         "pdf.fonttype": 42, "axes.titleweight": "normal"})
    only = set(args.only.split(",")) if args.only else None
    run = Run(args.results, args.operating_point) if args.results else None
    jobs = []
    if run:
        jobs += [(name, lambda theme, f=f: f(run, theme)) for name, f in FIGURES]
    if args.problems:
        jobs.append(("problems", lambda theme: figure_problems(args.problems, theme)))
        jobs.append(("problems-best", lambda theme: figure_problems_best(args.problems, theme)))
    for name, build in jobs:
        if only and name not in only:
            continue
        for theme_name, theme in THEMES.items():
            with plt.rc_context({"axes.titlecolor": theme["text"], "text.color": theme["text"]}):
                fig = build(theme)
            save(fig, args.out, name, theme_name, args.png)
        print(f"{name}: written")


if __name__ == "__main__":
    main()
