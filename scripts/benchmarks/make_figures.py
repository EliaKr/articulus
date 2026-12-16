#!/usr/bin/env python3
"""Curated benchmark figures for the docs and the paper, from the result directories of
run_benchmarks.sh, run_cross_library.sh and run_problems.sh.

    scripts/benchmarks/make_figures.py --results bench-results --cross cross-results \
        --problems problem-results --out docs/benchmarks/figures

Every figure is written three times: <name>-light.svg and <name>-dark.svg for the docs (a
<picture> with prefers-color-scheme picks one) and <name>.pdf (light) for the paper. The picks
(which robots, algorithms, batch sizes) are the PICKS list right below: change a line there to
swap them. Cells are medians over the repetitions, exactly as in make_tables.py.

  batch      time per complete batch (log), clustered by batch size, one panel per robot and
             algorithm; Pinocchio and the scalar CPU run the batch robot by robot on one thread,
             and a hatched cap shows what CUDA's end-to-end (transfers) adds to compute
  speedup    speed-up over Pinocchio per (robot, algorithm) and batch size, a heatmap per
             backend, compute only
  products   matrix-free JVP/VJP speed-up over the dense-Jacobian route, per robot
  libraries  frax, Bard and GRiD against Articulus on the individual algorithms (their time /
             Articulus's), per algorithm, robot and batch size
  problems   whole problems against the other libraries, per problem, robot and batch size
  problems-best  the same, the fastest other library against the fastest Articulus scheme
  problems-best-sim  paper layout (problems as columns) for sim, sim_dr and bptt
  problems-best-opt  paper layout (problems as columns) for trajopt_fd, trajopt_id and ik
  overhead   what the Python bindings and PyTorch add to the C++ call
"""
import argparse
import csv
import math
import os
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_tables  # noqa: E402

# ---------------------------------------------------------------------------- picks
PICKS = {
    # Robots of figures 1 and 2 (columns of figure 1, row groups of figure 2), at their
    # nominal pose, and their batches.
    "robots": ["go2-floating", "g1-floating", "talos-floating"],
    # Batch sizes of figures 1 and 2 (the threaded Pinocchio and CPU loops start at 16).
    "batches": [16, 128, 512, 1024, 4096],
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
                           ("ABA VJP", "ABA-vjp", "ABA-deriv+matvec^T"),
                           ("A_G", "AG", "AG"), ("CMM", "CMM", "CMM")],
    "speedup_backends": ("CPU-16T", "SIMD-16T"),
    # Figure 3: (label, product, dense route), one panel per backend.
    "products": [("RNEA JVP", "RNEA-jvp", "RNEA-deriv+CRBA+matvec"),
                 ("ABA JVP", "ABA-jvp", "ABA-deriv+matvec"),
                 ("RNEA VJP", "RNEA-vjp", "RNEA-deriv+CRBA+matvec^T"),
                 ("ABA VJP", "ABA-vjp", "ABA-deriv+matvec^T")],
    "products_backends": ("CPU", "SIMD-16T"),
    "products_robots": 4096,
    # Figure 4: rows = algorithm x robot; panels (other backend, Articulus backend, title), each
    # pair on the same thread count or the same GPU precision.
    "libraries_algorithms": [("RNEA", "RNEA"), ("ABA", "ABA"), ("CRBA", "CRBA"),
                             ("∇ABA", "ABA-deriv"), ("ABA VJP", "ABA-vjp")],
    "libraries_robots": ["go2-floating", "g1-floating", "talos-floating"],
    "libraries_batches": [1, 16, 128, 1024, 4096],
    "libraries_panels": [("frax-CPU", "SIMD", "frax vs Articulus C++, 1T"),
                         ("frax-CPU", "jax-CPU", "frax vs Articulus JAX, 1T"),
                         ("Bard-CPU", "SIMD", "Bard vs Articulus C++, 1T"),
                         ("frax-CUDA-f32", "CUDA-f32", "frax vs Articulus C++, f32"),
                         ("frax-CUDA-f32", "jax-CUDA-f32", "frax vs Articulus JAX, f32"),
                         ("Bard-CUDA-f32", "CUDA-f32", "Bard vs Articulus C++, f32"),
                         ("GRiD-C++-CUDA-f32", "CUDA-f32", "GRiD C++ vs Articulus C++, f32"),
                         ("GRiD-CUDA-f32", "torch-CUDA-f32", "GRiD Torch vs Articulus Torch, f32")],
    # Figures 5 and 6: rows = problem x robot. No sim_contacts: of the other libraries only
    # Pinocchio has contact dynamics, on one thread; the problem tables have it.
    "problems": ("sim", "sim_dr", "trajopt_fd", "trajopt_id", "bptt", "ik"),
    "problems_best_sim": ("sim", "sim_dr", "bptt"),
    "problems_best_opt": ("trajopt_fd", "trajopt_id", "ik"),
    "problems_robots": ("panda", "go2", "g1", "talos"),
    "problems_batches": [1, 16, 128, 1024, 4096],
    # Figure 5: split into four surface groups: C++ only, Python only (no PyTorch, no JAX),
    # PyTorch only, and JAX only.
    "problems_groups": [
        ("C++ only", [
            ("Pinocchio-C++-16T", "SIMD-C++-16T", "Pinocchio C++ vs SIMD C++, 16T"),
            ("GRiD-C++-CUDA-f32", "CUDA-C++-f32", "GRiD C++ vs Articulus C++, f32"),
        ]),
        ("Python only", [
            ("Pinocchio", "SIMD", "Pinocchio Py vs SIMD Py, 1T"),
            ("Pinocchio-16T", "SIMD-16T", "Pinocchio Py vs SIMD Py, 16T"),
        ]),
        ("PyTorch only", [
            ("GRiD-CUDA-f32", "CUDA-f32", "GRiD Torch vs Articulus Torch, f32"),
            ("Bard-CUDA-f32", "CUDA-f32", "Bard vs Articulus Torch, f32"),
        ]),
        ("JAX only", [
            ("frax-CPU-16T", "JAX-CPU-16T", "frax vs Articulus JAX, 16T"),
            ("frax-CUDA-f32", "JAX-CUDA-f32", "frax vs Articulus JAX, f32"),
        ]),
    ],
    # Figure 7: the model of the overhead bars, and its panels: (title, robots, [(label, Python
    # backend)]).
    "overhead_model": "g1-floating",
    "overhead_panels": [("1 robot", 1, [("bindings", "Python-CPU"), ("batch", "Python-SIMD"),
                                        ("torch CPU", "torch-CPU"),
                                        ("torch CUDA f32", "torch-CUDA-f32"),
                                        ("JAX CPU", "jax-CPU"),
                                        ("JAX CUDA f32", "jax-CUDA-f32")]),
                        ("1,024 robots", 1024, [("batch", "Python-SIMD"),
                                                ("torch CPU", "torch-CPU"),
                                                ("torch CUDA f32", "torch-CUDA-f32"),
                                                ("JAX CPU", "jax-CPU"),
                                                ("JAX CUDA f32", "jax-CUDA-f32")])],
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

NAMES = dict(make_tables.MODELS)
DOF = {"panda": 9, "panda-mimic": 8, "go2": 12, "go2-floating": 18, "g1": 23,
       "g1-floating": 29, "talos": 44, "talos-floating": 50}
LABELS = {"CPU": "CPU", "CPU-16T": "CPU 16T", "Pinocchio": "Pinocchio", "SIMD": "SIMD 1T", "SIMD-8T": "SIMD 8T",
          "SIMD-16T": "SIMD 16T", "CUDA-f64": "CUDA f64", "CUDA-f32": "CUDA f32"}
PROBLEM_TITLES = {"bptt": "BPTT", "ik": "IK", "sim": "Simulation",
                  "sim_contacts": "Sim., contacts", "sim_dr": "Sim., randomized",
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
    """Medians of the result directories (see make_tables.Store and make_tables.Cells). A row
    is a model variant at its nominal pose."""

    def __init__(self, results=None, cross=None, problems=None, data=None):
        store = make_tables.Store()
        if data:
            with open(data, newline="") as handle:
                for row in csv.DictReader(handle):
                    key = (row["family"], row["model"], row["pose"], row["backend"],
                           int(row["robots"]), row["algorithm"], row["mode"])
                    store.values[key].append((float(row["median"]),
                                              float(row["median_ns_per_batch"])))
        if results:
            store.read(results, "C++")
        if cross:
            store.read(cross, "cross-library")
        if problems:
            store.read(problems, "problem")
        self.cells = make_tables.Cells(store)

    def get(self, model, backend, algo, mode="compute", robots=1):
        return self.cells.algo(model, make_tables.nominal_pose(model), backend, robots, algo,
                               mode)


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


def heatmap(ax, theme, row_labels, columns, values, title, notes=None, edges=None,
            val_fontsize=7, note_fontsize=5.5, show_xlabel=True):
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
                ax.text(j, i - (0.14 if note else 0), ratio_text(ratio), ha="center",
                        va="center", fontsize=val_fontsize, color=ink)
                if note:
                    ax.text(j, i + 0.22, note, ha="center", va="center",
                            fontsize=note_fontsize, color=ink)
            else:
                ax.text(j, i, ratio or "–", ha="center", va="center", fontsize=val_fontsize,
                        color=theme["muted"])
            edge = edges[i][j] if edges else None
            if edge:
                color, style = edge if isinstance(edge, tuple) else (edge, "-")
                ax.add_patch(matplotlib.patches.Rectangle((j - 0.45, i - 0.41), 0.90, 0.82,
                                                          fill=False, edgecolor=color,
                                                          linestyle=style, linewidth=1.6))
    ax.set_xticks(range(len(columns)))
    ax.set_xticklabels([robots_label(c) for c in columns], fontsize=7.5, color=theme["text"])
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=7.5, color=theme["text"])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if show_xlabel:
        ax.set_xlabel("Robots per batch", fontsize=8, color=theme["muted"])
    if title:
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
        value = run.get(row, candidate, algo, robots=robots)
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
    algorithm; the hatched cap is what CUDA's end-to-end adds to compute (the host backends are
    compute only), and each SIMD/CUDA bar is
    labelled with its speed-up over Pinocchio (PINOCCHIO_BASELINE)."""
    algorithms, robots, batches = PICKS["batch_algorithms"], PICKS["robots"], PICKS["batches"]
    bars = [b for b in BATCH_BARS
            if any(run.get(r, b[0], a, robots=n)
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
                color = bar_color(theme, implementation, threads)
                own = pin_algo if implementation == "Pinocchio" else algo
                for g, n in enumerate(batches):
                    compute = run.get(row, backend, own, robots=n)
                    if compute is None:
                        continue
                    end = run.get(row, backend, own, "end-to-end", robots=n)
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
            ax.set_title(f"{NAMES[row]} · {label}", fontsize=9, pad=5)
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
                                            label="CUDA end-to-end extra (transfers)"))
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
    PINOCCHIO_BASELINE), compute only, one column per backend. (The host backends have no
    end-to-end rows; CUDA's transfers are the hatched caps of the batch figure.)"""
    algorithms, robots = PICKS["speedup_algorithms"], PICKS["robots"]
    batches = PICKS["batches"]
    backends = PICKS["speedup_backends"]
    rows = [(row, label, algo, pin_algo) for label, algo, pin_algo in algorithms
            for row in robots if run.get(row, "Pinocchio", pin_algo)]
    height = 0.22 * len(rows) + 1.2
    width = 3.6 * len(backends) + 1.8
    fig, grid = plt.subplots(1, len(backends), squeeze=False,
                             figsize=(width, height))
    fig.patch.set_facecolor(theme["surface"])
    fig.subplots_adjust(left=1.75 / width, right=0.99, top=1 - 0.45 / height, bottom=0.95 / height,
                        wspace=0.08)
    for c, backend in enumerate(backends):
        values = []
        for row, _, algo, pin_algo in rows:
            line = []
            for n in batches:
                pin = pinocchio_per_robot(run, row, backend, pin_algo, n)
                value = run.get(row, backend, algo, robots=n)
                line.append(pin / value if pin and value else None)
            values.append(line)
        ax = grid[0][c]
        heatmap(ax, theme, [f"{NAMES[row]} · {label}" for row, label, _, _ in rows], batches,
                values, f"{LABELS[backend]}")
        if c:
            ax.set_yticklabels([])
    heat_footer(fig, theme, "Pinocchio",
                "Pinocchio runs the batch on as many threads as each column (one robot per call, "
                "a pool of workers), float64.\nCPU 16T: Articulus's scalar algorithms over the "
                "batch the same way (no SIMD). VJP rows: against Pinocchio's derivatives followed "
                "by the products with the cotangent.")
    return fig


# ---------------------------------------------------------------------------- figure 3
def figure_products(run, theme):
    """Matrix-free JVP/VJP over the dense-Jacobian route, per robot, one panel per backend."""
    products, backends = PICKS["products"], PICKS["products_backends"]
    robots_per_batch = PICKS["products_robots"]
    models = [m for m, _ in make_tables.MODELS]
    width = 2.9 * len(backends) + 1.4
    fig, axes = new_figure(theme, width, 3.4, len(backends))
    fig.subplots_adjust(left=1.45 / width, right=0.99, top=0.88, bottom=0.2, wspace=0.06)
    for c, (ax, backend) in enumerate(zip(axes, backends)):
        values = []
        for model in models:
            line = []
            for _, product, dense in products:
                p = run.get(model, backend, product, robots=robots_per_batch)
                d = run.get(model, backend, dense, robots=robots_per_batch)
                line.append(d / p if p and d else None)
            values.append(line)
        where = ("" if backend in make_tables.SINGLE_ROBOT
                 else f", {robots_per_batch} robots")
        heatmap(ax, theme, [f"{NAMES[m]} ({DOF[m]} DoF)" for m in models], [0] * len(products),
                values, f"{LABELS[backend]}{where}")
        ax.set_xticklabels([p[0] for p in products], fontsize=7.5, rotation=0)
        ax.set_xlabel("")
        if c:
            ax.set_yticklabels([])
    heat_footer(fig, theme, "Dense", "Dense: the dense Jacobian(s) + a matrix-vector product.")
    return fig


def ratio_heatmaps(run, theme, rows, row_label, panels, batches, value, footer):
    """One heatmap per panel (other backend, Articulus backend, title): value(row, other,
    ours, n) is the other's time over Articulus's, a marker string or None."""
    keep = [r for r in rows if any(value(r, o, a, n) is not None
                                   for o, a, _ in panels for n in batches)]
    panels = [p for p in panels if any(value(r, p[0], p[1], n) is not None
                                       for r in keep for n in batches)]
    if not keep or not panels:
        return None
    width = 2.3 * len(panels) + 1.6
    height = 0.24 * len(keep) + 1.5
    fig, axes = new_figure(theme, width, height, len(panels))
    fig.subplots_adjust(left=1.45 / width, right=0.995, top=1 - 0.5 / height,
                        bottom=0.85 / height, wspace=0.06)
    for c, (ax, (other, ours, title)) in enumerate(zip(axes, panels)):
        heatmap(ax, theme, [row_label(r) for r in keep], batches,
                [[value(r, other, ours, n) for n in batches] for r in keep], title)
        if c:
            ax.set_yticklabels([])
    heat_footer(fig, theme, "Other library", footer)
    return fig


def figure_libraries(run, theme):
    """frax, Bard and GRiD against Articulus on the individual algorithms, compute, per robot."""
    rows = [(label, algo, model) for label, algo in PICKS["libraries_algorithms"]
            for model in PICKS["libraries_robots"]]

    def value(row, other, ours, n):
        _, algo, model = row
        theirs, mine = run.get(model, other, algo, robots=n), run.get(model, ours, algo, robots=n)
        return theirs / mine if theirs and mine else None

    return ratio_heatmaps(run, theme, rows, lambda r: f"{NAMES[r[2]]} · {r[0]}",
                          PICKS["libraries_panels"], PICKS["libraries_batches"], value,
                          "Compute, per robot, nominal pose; CPU on one thread each, GPU in "
                          "single precision.")


# ---------------------------------------------------------------------------- problems
def figure_problems(run, theme):
    """Whole problems: another library's time per batch over Articulus's on the matching
    backend, split into four surface groups (C++ only, Python only, PyTorch only, JAX only),
    compute, per problem, robot and batch size."""
    cells = run.cells
    rows = [(problem, model) for problem in PICKS["problems"]
            for model in PICKS["problems_robots"]]
    batches = PICKS["problems_batches"]

    def value(row, other, ours, n):
        problem, model = row
        theirs, mine = cells.problem(model, other, n, problem), cells.problem(model, ours, n, problem)
        if theirs == "OOM":
            return "OOM"
        return theirs / mine if isinstance(theirs, float) and isinstance(mine, float) else None

    all_panels = [p for _, grp in PICKS["problems_groups"] for p in grp]
    keep = [r for r in rows if any(value(r, o, a, n) is not None
                                   for o, a, _ in all_panels for n in batches)]
    if not keep:
        return None

    active_groups = []
    for gtitle, grp in PICKS["problems_groups"]:
        gpanels = [p for p in grp if any(value(r, p[0], p[1], n) is not None
                                         for r in keep for n in batches)]
        if gpanels:
            active_groups.append((gtitle, gpanels))
    if not active_groups:
        return None

    flat_panels = [p for _, grp in active_groups for p in grp]
    width = 2.3 * len(flat_panels) + 1.6
    height = 0.24 * len(keep) + 1.85
    fig, axes = new_figure(theme, width, height, len(flat_panels))
    fig.subplots_adjust(left=1.45 / width, right=0.995, top=1 - 0.82 / height,
                        bottom=0.85 / height, wspace=0.08)
    row_labels = [f"{PROBLEM_TITLES.get(r[0], r[0])} · {NAMES[r[1]]}" for r in keep]
    idx = 0
    for g_idx, (gtitle, grp) in enumerate(active_groups):
        start_idx = idx
        for other, ours, title in grp:
            ax = axes[idx]
            heatmap(ax, theme, row_labels, batches,
                    [[value(r, other, ours, n) for n in batches] for r in keep], title)
            if idx > 0:
                ax.set_yticklabels([])
            idx += 1
        end_idx = idx - 1
        # Group super-header centered above this group's panels
        box_l = axes[start_idx].get_position()
        box_r = axes[end_idx].get_position()
        cx = 0.5 * (box_l.x0 + box_r.x1)
        top_y = box_l.y1 + 0.34 / height
        fig.text(cx, top_y, gtitle, ha="center", va="bottom", fontsize=9, fontweight="bold",
                 color=theme["text"])
        if g_idx > 0:
            prev_r = axes[start_idx - 1].get_position().x1
            sep_x = 0.5 * (prev_r + box_l.x0)
            fig.add_artist(plt.Line2D([sep_x, sep_x], [box_l.y0, top_y + 0.16 / height],
                                      transform=fig.transFigure, color=theme["axis"],
                                      linewidth=0.9, linestyle="-"))
    heat_footer(fig, theme, "Other library",
                "Compute (inputs and results where each library computes), grouped by surface: "
                "C++ only, Python only (no PyTorch/JAX), PyTorch only, and JAX only; OOM: the "
                "other library ran out of device memory.")
    return fig


# Which Articulus scheme + surface a problem backend is: (color, linestyle) per theme.
# Solid borders: C++ / CUDA-C++ harnesses; dashed borders: Python / PyTorch; dotted: JAX.
SCHEME_EDGES = {
    "light": {
        "CPU (C++)":    ("#15803d", "-"),   # forest emerald
        "SIMD (C++)":   ("#6d28d9", "-"),   # deep violet
        "CUDA (C++)":   ("#c2410c", "-"),   # burnt orange
        "CPU (Py)":     ("#0891b2", "--"),  # deep cyan
        "SIMD (Py)":    ("#c026d3", "--"),  # vivid fuchsia
        "CUDA (Torch)": ("#ca8a04", "--"),  # rich gold
        "JAX (CPU)":    ("#0284c7", ":"),   # sky blue
        "JAX (CUDA)":   ("#dc2626", ":"),   # crimson
    },
    "dark": {
        "CPU (C++)":    ("#22c55e", "-"),   # bright green
        "SIMD (C++)":   ("#a78bfa", "-"),   # bright violet
        "CUDA (C++)":   ("#fb923c", "-"),   # bright orange
        "CPU (Py)":     ("#22d3ee", "--"),  # bright cyan
        "SIMD (Py)":    ("#e879f9", "--"),  # bright fuchsia
        "CUDA (Torch)": ("#facc15", "--"),  # bright yellow
        "JAX (CPU)":    ("#38bdf8", ":"),   # bright sky
        "JAX (CUDA)":   ("#f87171", ":"),   # bright coral
    },
}


def scheme(backend):
    if backend.startswith("JAX-CUDA"):
        return "JAX (CUDA)"
    if backend.startswith("JAX-CPU"):
        return "JAX (CPU)"
    family = "CUDA" if backend.startswith("CUDA") else backend.split("-")[0]
    if "-C++" in backend:
        return f"{family} (C++)"
    return "CUDA (Torch)" if family == "CUDA" else f"{family} (Py)"


def articulus_backend(backend):
    """Articulus's problem backends: SIMD, scalar CPU, CUDA (C++/Torch), and JAX."""
    return backend.split("-")[0] in ("SIMD", "CPU", "CUDA", "JAX")


def _is_all_surfaces_problem(b):
    # All surfaces (C++, Python, PyTorch, JAX): GPU f32 + CPU f64
    return not b.endswith("-f64")


def _is_cpp_problem(b):
    return "-C++" in b and not b.endswith("-f64")


def _is_python_only_problem(b):
    # Pure Python (no PyTorch, no JAX, no C++): Articulus CPU*/SIMD* and Pinocchio*
    return "-C++" not in b and not b.startswith(("CUDA", "JAX-", "frax-", "Bard-", "GRiD-"))


def _is_pytorch_only_problem(b):
    # PyTorch only (GPU f32): Articulus CUDA-f32, GRiD-CUDA-f32, Bard-CUDA-f32
    return b in ("CUDA-f32", "GRiD-CUDA-f32", "Bard-CUDA-f32")


def _is_jax_only_problem(b):
    # JAX only (CPU f64 + GPU f32): Articulus JAX-* and frax-*
    return (b.startswith("JAX-") or b.startswith("frax-")) and not b.endswith("-f64")


PROBLEMS_BEST_REGIMES = [
    ("Best of all surfaces (GPU f32 + CPU f64)", "All surfaces\n(GPU f32 + CPU f64)", _is_all_surfaces_problem),
    ("C++ only (GPU f32 + CPU f64)", "C++ only\n(GPU f32 + CPU f64)", _is_cpp_problem),
    ("Python only (CPU f64)", "Python only\n(CPU f64)", _is_python_only_problem),
    ("PyTorch only (GPU f32)", "PyTorch only\n(GPU f32)", _is_pytorch_only_problem),
    ("JAX only (GPU f32 + CPU f64)", "JAX only\n(GPU f32 + CPU f64)", _is_jax_only_problem),
]


def fastest_problem_backend(cells, backends, problem, model, n, ours, allow):
    best = None
    for backend in backends:
        if articulus_backend(backend) != ours or not allow(backend):
            continue
        for mode in ("compute", "end-to-end"):
            t = cells.problem(model, backend, n, problem, mode)
            if isinstance(t, float) and (best is None or t < best[0]):
                best = (t, backend)
    return best


def figure_problems_best(run, theme):
    """Whole problems, best against best in four surface regimes (columns) for the website:
      1. C++ only (GPU float32 + CPU double);
      2. Python only (CPU double, no PyTorch, no JAX);
      3. PyTorch only (GPU float32);
      4. JAX only (GPU float32 + CPU double).
    Per problem, robot and batch size: the fastest other library over the fastest Articulus scheme,
    with the cell border naming Articulus's scheme and the small line naming the other library."""
    cells = run.cells
    batches = PICKS["problems_batches"]
    backends = sorted({k[3] for k in cells.batch if k[0] == "problems"})
    edge_map = SCHEME_EDGES["dark" if theme is THEMES["dark"] else "light"]
    kept = []
    panel_data = [([], [], []) for _ in PROBLEMS_BEST_REGIMES]  # (values, notes, edges) per regime
    used_schemes = set()
    for problem in PICKS["problems"]:
        for model in PICKS["problems_robots"]:
            row_panels = []
            any_val = False
            for _, _, allow in PROBLEMS_BEST_REGIMES:
                line, note, edge = [], [], []
                for n in batches:
                    mine = fastest_problem_backend(cells, backends, problem, model, n, True, allow)
                    theirs = fastest_problem_backend(cells, backends, problem, model, n, False,
                                                     allow)
                    if not (mine and theirs):
                        line.append(None), note.append(None), edge.append(None)
                        continue
                    any_val = True
                    line.append(theirs[0] / mine[0])
                    note.append(theirs[1].replace("-CUDA", "").replace("-", " "))
                    sc = scheme(mine[1])
                    used_schemes.add(sc)
                    edge.append(edge_map[sc])
                row_panels.append((line, note, edge))
            if any_val:
                kept.append((problem, model))
                for idx, (line, note, edge) in enumerate(row_panels):
                    panel_data[idx][0].append(line)
                    panel_data[idx][1].append(note)
                    panel_data[idx][2].append(edge)
    if not kept:
        return None
    active = [(reg, dat) for reg, dat in zip(PROBLEMS_BEST_REGIMES, panel_data)
              if any(v is not None for row in dat[0] for v in row)]
    if not active:
        return None
    height = 0.36 * len(kept) + 1.85
    width = 4.6 * len(active) + 2.0
    fig, axes = new_figure(theme, width, height, len(active))
    fig.subplots_adjust(left=1.55 / width, right=0.992, top=1 - 0.78 / height,
                        bottom=1.02 / height, wspace=0.05)
    row_labels = [f"{PROBLEM_TITLES.get(p, p)} · {NAMES[m]}" for p, m in kept]
    for c, (ax, ((title, _, _), (values, notes, edges))) in enumerate(zip(axes, active)):
        heatmap(ax, theme, row_labels, batches, values, title, notes, edges)
        if c:
            ax.set_yticklabels([])
    handles = [matplotlib.patches.Patch(facecolor=theme["surface"], edgecolor=color,
                                        linestyle=style, linewidth=1.8, label=f"Articulus {name}")
               for name, (color, style) in edge_map.items() if name in used_schemes]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.04 / height),
               ncol=len(handles), frameon=False, fontsize=7.5, labelcolor=theme["text"])
    heat_footer(
        fig, theme, "Other library",
        "Best of all surfaces (GPU f32 + CPU f64), plus per-surface splits: C++ only, Python only "
        "(CPU f64, no PyTorch/JAX), PyTorch only (GPU f32), and JAX only (GPU f32 + CPU f64).\n"
        "Each side's fastest backend, thread count and timing mode. Border: Articulus's fastest "
        "scheme (solid: C++, dashed: Python/PyTorch, dotted: JAX); small line: fastest other library.")
    return fig


def figure_problems_best_columns(run, theme, problems):
    """Paper layout of problems-best: four surface regimes as rows and one column per problem."""
    cells = run.cells
    batches = PICKS["problems_batches"]
    backends = sorted({k[3] for k in cells.batch if k[0] == "problems"})
    edge_map = SCHEME_EDGES["dark" if theme is THEMES["dark"] else "light"]
    robots = list(PICKS["problems_robots"])
    kept_problems = []
    grid_data = [[] for _ in PROBLEMS_BEST_REGIMES]
    used_schemes = set()
    for problem in problems:
        col_panels = []
        any_val = False
        for _, _, allow in PROBLEMS_BEST_REGIMES:
            values, notes, edges = [], [], []
            for model in robots:
                line, note, edge = [], [], []
                for n in batches:
                    mine = fastest_problem_backend(cells, backends, problem, model, n, True, allow)
                    theirs = fastest_problem_backend(cells, backends, problem, model, n, False,
                                                     allow)
                    if not (mine and theirs):
                        line.append(None), note.append(None), edge.append(None)
                        continue
                    any_val = True
                    line.append(theirs[0] / mine[0])
                    note.append(theirs[1].replace("-CUDA", "").replace("-", " "))
                    sc = scheme(mine[1])
                    used_schemes.add(sc)
                    edge.append(edge_map[sc])
                values.append(line)
                notes.append(note)
                edges.append(edge)
            col_panels.append((values, notes, edges))
        if any_val:
            kept_problems.append(problem)
            for r, panel in enumerate(col_panels):
                grid_data[r].append(panel)
    if not kept_problems:
        return None

    active_rows = [(reg, row_panels) for reg, row_panels in zip(PROBLEMS_BEST_REGIMES, grid_data)
                   if any(v is not None for vals, _, _ in row_panels for line in vals for v in line)]
    if not active_rows:
        return None
    nrows, ncols = len(active_rows), len(kept_problems)
    width = 4.4 * ncols + 1.15
    height = 0.44 * len(robots) * nrows + 2.05
    fig, grid = plt.subplots(nrows, ncols, figsize=(width, height), squeeze=False)
    fig.patch.set_facecolor(theme["surface"])
    fig.subplots_adjust(left=1.05 / width, right=0.992, top=1 - 0.78 / height,
                        bottom=0.95 / height, wspace=0.05, hspace=0.14)
    row_labels = [NAMES[m] for m in robots]
    for r, ((_, regime_label, _), row_panels) in enumerate(active_rows):
        for c, problem in enumerate(kept_problems):
            ax = grid[r][c]
            values, notes, edges = row_panels[c]
            title = PROBLEM_TITLES.get(problem, problem) if r == 0 else None
            heatmap(ax, theme, row_labels, batches, values, title, notes, edges,
                    val_fontsize=7.2, note_fontsize=5.2, show_xlabel=(r == nrows - 1))
            if r == 0:
                ax.title.set_fontsize(9)
            if c > 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(regime_label, fontsize=8, color=theme["text"], labelpad=8)
            if r < nrows - 1:
                ax.set_xticklabels([])
    handles = [matplotlib.patches.Patch(facecolor=theme["surface"], edgecolor=color,
                                        linestyle=style, linewidth=1.6, label=f"Articulus {name}")
               for name, (color, style) in edge_map.items() if name in used_schemes]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.04 / height),
               ncol=len(handles), frameon=False, fontsize=7.8, labelcolor=theme["text"])
    heat_footer(
        fig, theme, "Other library",
        "Rows: Best of all surfaces (GPU f32 + CPU f64), C++ only, Python only (CPU f64, no "
        "PyTorch/JAX), PyTorch only (GPU f32), and JAX only (GPU f32 + CPU f64).\n"
        "Each side's fastest backend, thread count and timing mode. Border: Articulus's fastest "
        "scheme (solid: C++, dashed: Python/PyTorch, dotted: JAX); small line: fastest other library.")
    return fig


def figure_problems_best_sim(run, theme):
    return figure_problems_best_columns(run, theme, PICKS["problems_best_sim"])


def figure_problems_best_opt(run, theme):
    return figure_problems_best_columns(run, theme, PICKS["problems_best_opt"])


# ---------------------------------------------------------------------------- overhead
OVERHEAD_KINDS = [("Value", lambda r: not r.endswith(("-jvp", "-vjp", "-deriv"))
                   and r not in ("Minv", "M-matvec", "Minv-matvec")),
                  ("JVP", lambda r: r.endswith("-jvp") or r in ("M-matvec", "Minv-matvec")),
                  ("VJP", lambda r: r.endswith("-vjp")),
                  ("Dense derivatives", lambda r: r.endswith("-deriv") or r == "Minv")]


def figure_overhead(run, theme):
    """The excess of the Python call over the C++ call on one model, per surface and batch size:
    one bar per kind of row, its height the median excess relative to the C++ call (log scale),
    its label the median excess in us."""
    cells, model = run.cells, PICKS["overhead_model"]
    pose = make_tables.nominal_pose(model)
    cpp_of = {python: cpp for _, _, pairs in make_tables.OVERHEAD_SURFACES for python, cpp in pairs}

    def excess(python, n, kind):
        relative, absolute = [], []
        for row in make_tables.ROWS:
            if not kind(row):
                continue
            value = cells.overhead(model, pose, python, n, row)
            reference = cells.cpp_batch(model, pose, cpp_of[python], n, row)
            if value is not None and reference is not None:
                relative.append(100 * (value - reference) / reference)
                absolute.append((value - reference) / 1e3)
        if not relative:
            return None
        return statistics.median(relative), statistics.median(absolute)

    panels = []
    for title, n, raw_groups in PICKS["overhead_panels"]:
        data, groups = [], []
        for label, python in raw_groups:
            bars = [excess(python, n, kind) for _, kind in OVERHEAD_KINDS]
            if any(bars):
                data.append(bars)
                groups.append((label, python))
        if groups:
            panels.append((title, data, groups))
    if not panels:
        return None
    width_ratios = [len(groups) for _, _, groups in panels]
    fig_w = max(7.6, 0.92 * sum(width_ratios) + 1.2)
    fig, axes = new_figure(theme, fig_w, 3.5, ncols=len(panels), sharey=True,
                           gridspec_kw={"width_ratios": width_ratios, "wspace": 0.06})
    fig.subplots_adjust(left=0.08, right=0.99, top=0.78, bottom=0.2)
    width = 0.8 / len(OVERHEAD_KINDS)
    for ax, (title, data, groups) in zip(axes, panels):
        style_axes(ax, theme, logx=False, logy=True)
        ax.grid(False, axis="x")
        for k, (name, _) in enumerate(OVERHEAD_KINDS):
            for g, line in enumerate(data):
                if line[k] is None:
                    continue
                x = g + (k - (len(OVERHEAD_KINDS) - 1) / 2) * width
                relative, absolute = line[k]
                if relative <= 1.0:
                    ax.annotate("~0%", (x, 1.05), xytext=(0, 1), textcoords="offset points",
                                ha="center", va="bottom", fontsize=5, color=theme["muted"])
                    continue
                ax.bar(x, relative, width * 0.92, color=theme["series"][k], linewidth=0,
                       label=name if g == 0 else None)
                ax.annotate(f"{absolute:.0f}" if absolute >= 10 else f"{absolute:.1f}",
                            (x, relative), xytext=(0, 2), textcoords="offset points",
                            ha="center", va="bottom", fontsize=5.5, color=theme["muted"])
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([label for label, _ in groups], fontsize=7.5, color=theme["text"])
        ax.set_xlim(-0.5, len(groups) - 0.5)
        ax.set_title(title, fontsize=8.5, pad=4)
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.4g}%"))
    axes[0].set_ylabel("Excess over C++ (log)", fontsize=8)
    axes[0].set_ylim(bottom=1.0, top=axes[0].get_ylim()[1] * 2.5)
    handles = [matplotlib.patches.Patch(facecolor=theme["series"][k], label=name)
               for k, (name, _) in enumerate(OVERHEAD_KINDS)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.93),
               ncol=len(handles), frameon=False, fontsize=7.5, labelcolor=theme["text"])
    fig.suptitle(f"Python, PyTorch & JAX overhead over the C++ call, {NAMES[model]}", fontsize=9,
                 color=theme["text"], y=0.985)
    fig.text(0.54, 0.02, "Bar: the median, over each kind of row, of the Python/PyTorch/JAX call's "
             "excess in % of the C++ call; label: that excess in µs.", ha="center", fontsize=6.5,
             color=theme["muted"])
    return fig


# ---------------------------------------------------------------------------- main
FIGURES = [("batch", figure_batch), ("speedup", figure_speedup), ("products", figure_products),
           ("libraries", figure_libraries), ("problems", figure_problems),
           ("problems-best", figure_problems_best),
           ("problems-best-sim", figure_problems_best_sim),
           ("problems-best-opt", figure_problems_best_opt),
           ("overhead", figure_overhead)]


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
    parser.add_argument("--results", help="run_benchmarks.sh's directory")
    parser.add_argument("--cross", help="run_cross_library.sh's directory")
    parser.add_argument("--problems", help="run_problems.sh's directory")
    parser.add_argument("--data", help="aggregated benchmarks_data.csv from make_tables.py")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--only", help="comma-separated figure names")
    parser.add_argument("--png", action="store_true", help="also write PNG previews")
    args = parser.parse_args()
    if not (args.results or args.data):
        parser.error("one of --results or --data is required")
    os.makedirs(args.out, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none",
                         "pdf.fonttype": 42, "axes.titleweight": "normal"})
    only = set(args.only.split(",")) if args.only else None
    run = Run(args.results, args.cross, args.problems, args.data)
    for name, build in FIGURES:
        if only and name not in only:
            continue
        written = False
        for theme_name, theme in THEMES.items():
            with plt.rc_context({"axes.titlecolor": theme["text"], "text.color": theme["text"]}):
                fig = build(run, theme)
            if fig is None:
                break
            save(fig, args.out, name, theme_name, args.png)
            written = True
        print(f"{name}: {'written' if written else 'no data, skipped'}")


if __name__ == "__main__":
    main()
