#!/usr/bin/env python3
"""Time cost of per-robot parameters: a baseline build against shared and per-robot read paths.

Rounds interleave the three variants so drift hits them alike, and each row keeps its fastest round.
The per-robot variant uploads the model's own values, so every checksum must equal the baseline's:
this also checks that no algorithm reads a stale parameter.

    parameter_overhead.py --baseline DIR --build DIR --output-dir DIR
"""

import argparse
import csv
import io
import pathlib
import statistics
import subprocess
import sys
from collections import defaultdict

READ_FAMILIES = "dynamics,derivatives,jvp,vjp,center_of_mass,simulation"
CONTROL_FAMILIES = "kinematics,jacobian"
CONFIGURATIONS = [
    ("arm", []),
    ("go2", []),
    ("g1", []),
    ("talos", []),
    ("talos", ["--mimic", "constrain"]),
]


def run(binary, arguments):
    completed = subprocess.run([str(binary), "--output", "csv", *arguments], check=True, text=True,
                               stdout=subprocess.PIPE)
    return list(csv.DictReader(io.StringIO(completed.stdout)))


def key(row, mimic):
    return (row["family"], row["model"] + ("+mimic" if mimic else ""), row["pose"], row["precision"],
            row["scenario"], row["backend"], row["robots"], row["algorithm"], row["mode"])


def collect(args, executable, common, keep):
    """Returns {variant: {row key: [ns per round]}} and {variant: {row key: checksum}}."""
    times = {name: defaultdict(list) for name in ("baseline", "shared", "per-robot")}
    checksums = {name: {} for name in times}
    for round_index in range(args.rounds):
        for model, extra in CONFIGURATIONS:
            mimic = bool(extra)
            for variant in times:
                directory = args.baseline if variant == "baseline" else args.build
                parameters = ["--parameters", variant] if variant != "baseline" else []
                families = READ_FAMILIES
                if variant != "per-robot":
                    families += "," + CONTROL_FAMILIES
                rows = run(directory / executable,
                           ["--model", model, "--family", families, *common, *extra, *parameters])
                for row in rows:
                    if keep(row):
                        times[variant][key(row, mimic)].append(float(row["ns_per_robot"]))
                        checksums[variant][key(row, mimic)] = row["checksum"]
        print(f"{executable}: round {round_index + 1}/{args.rounds} done", file=sys.stderr, flush=True)
    return times, checksums


def percent(new, old):
    return 100.0 * (new / old - 1.0)


def summarize(name, times, checksums, output):
    rows = []
    mismatches = []
    for row_key, baseline in times["baseline"].items():
        for variant in ("shared", "per-robot"):
            if row_key in checksums[variant] and (
                    checksums[variant][row_key] != checksums["baseline"][row_key]):
                mismatches.append((variant, row_key))
        best = min(baseline)
        spread = percent(max(baseline), best)
        shared = min(times["shared"][row_key]) if row_key in times["shared"] else None
        per_robot = min(times["per-robot"][row_key]) if row_key in times["per-robot"] else None
        rows.append((row_key, best, spread, shared, per_robot))

    with open(output / f"{name}_rows.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["family", "model", "pose", "precision", "scenario", "backend", "robots",
                         "algorithm", "mode", "baseline_ns_per_robot", "baseline_spread_percent",
                         "shared_percent", "per_robot_percent"])
        for row_key, best, spread, shared, per_robot in rows:
            writer.writerow([*row_key, f"{best:.2f}", f"{spread:.2f}",
                             "" if shared is None else f"{percent(shared, best):.2f}",
                             "" if per_robot is None else f"{percent(per_robot, best):.2f}"])

    groups = defaultdict(lambda: ([], [], []))
    for row_key, best, spread, shared, per_robot in rows:
        family, model, _, precision, _, backend, *_ = row_key
        group = groups[(backend, precision, family)]
        group[0].append(spread)
        if shared is not None:
            group[1].append(percent(shared, best))
        if per_robot is not None:
            group[2].append(percent(per_robot, best))

    def describe(values):
        if not values:
            return "n/a"
        return (f"{statistics.median(values):+6.1f}% [{min(values):+6.1f}, {max(values):+6.1f}]")

    print(f"\n{name}: time per robot against the baseline: median [min, max] over rows; "
          "spread is the baseline's own slowest round over its fastest")
    print(f"{'backend':10s} {'precision':9s} {'family':15s} {'rows':>4s} {'spread':>7s}  "
          f"{'shared':28s} {'per-robot':28s}")
    for (backend, precision, family), (spreads, shared, per_robot) in sorted(groups.items()):
        print(f"{backend:10s} {precision:9s} {family:15s} {len(spreads):4d} "
              f"{statistics.median(spreads):6.1f}%  {describe(shared):28s} {describe(per_robot):28s}")
    print(f"{name}: checksum mismatches: {len(mismatches)}")
    for variant, row_key in mismatches[:20]:
        print(f"  {variant}: {row_key}")
    return len(mismatches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=pathlib.Path, required=True)
    parser.add_argument("--build", type=pathlib.Path, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--host-robots", default="64")
    parser.add_argument("--cuda-robots", default="4096")
    parser.add_argument("--only", choices=["cuda", "host"])
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    mismatches = 0
    common = ["--precision", "both", "--warmup", "20", "--iterations", "100",
              "--simulation-iterations", "3"]
    if args.only != "host":
        times, checksums = collect(args, "articulus_cuda_benchmarks",
                                   ["--robots", args.cuda_robots, *common],
                                   lambda row: row["mode"] == "compute")
        mismatches += summarize("cuda", times, checksums, args.output_dir)
    if args.only != "cuda":
        times, checksums = collect(args, "articulus_benchmarks",
                                   ["--robots", args.host_robots, *common],
                                   lambda row: row["backend"] in ("SIMD", "CPU")
                                   and row["mode"] == "compute")
        mismatches += summarize("host", times, checksums, args.output_dir)
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
