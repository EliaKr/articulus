#!/usr/bin/env python3
"""Time, memory, and upload cost of per-robot parameters.

Interleaves shared and per-robot read paths (and optionally a pre-feature --baseline build)
so drift hits variants alike, keeping each row's fastest round and checking that checksums
agree. Without --baseline (the default mode used by run_benchmarks.sh), also measures:
  - joint-dynamics overhead (armature, damping, friction: none / on-model / per-robot), and
  - memory and upload cost via articulus_parameter_cost / articulus_cuda_parameter_cost.

    parameter_overhead.py --build DIR --output-dir DIR
    parameter_overhead.py --baseline DIR --build DIR --output-dir DIR
"""

import argparse
import csv
import io
import math
import pathlib
import shutil
import statistics
import subprocess
import sys
from collections import defaultdict

READ_FAMILIES = "dynamics,derivatives,jvp,vjp,center_of_mass"
CONTROL_FAMILIES = "kinematics,jacobian"
DEFAULT_MODELS = ("panda", "go2", "g1", "talos", "talos-mimic")
COST_MODELS = "arm,panda,a1,go2,g1,talos"
JOINT_DYNAMICS_MODELS = ("g1", "talos")
JOINT_DYNAMICS_ROWS = "RNEA,ABA,ABA-vjp"


def maybe_pin(cmd, cpulist):
    if cpulist and shutil.which("taskset"):
        return ["taskset", "-c", cpulist, *cmd]
    return cmd


def run_csv(binary, arguments, cpulist=None):
    cmd = maybe_pin([str(binary), "--output", "csv", *arguments], cpulist)
    completed = subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE)
    return list(csv.DictReader(io.StringIO(completed.stdout)))


def key(row):
    return (row["family"], row["model"], row["pose"], row["precision"], row["scenario"],
            row["backend"], row["robots"], row["algorithm"], row["mode"])


def checksums_match(a, b, precision):
    if a == b:
        return True
    try:
        va, vb = float(a), float(b)
    except (TypeError, ValueError):
        return False
    # CUDA plain ABA uses a separate PrecomputedInertia kernel for shared parameters, so
    # float checksums can differ by a few ULPs (~4e-8 relative).
    tol = 1e-6 if precision == "float" else 1e-13
    return math.isclose(va, vb, rel_tol=tol, abs_tol=tol)


def collect(args, executable, common, keep, cpulist=None):
    """Returns {variant: {row key: [ns per round]}} and {variant: {row key: checksum}}."""
    variants = ("baseline", "shared", "per-robot") if args.baseline else ("shared", "per-robot")
    times = {name: defaultdict(list) for name in variants}
    checksums = {name: {} for name in variants}
    models = tuple(m.strip() for m in args.models.split(",") if m.strip())
    for round_index in range(args.rounds):
        for model in models:
            for variant in variants:
                directory = args.baseline if variant == "baseline" else args.build
                parameters = ["--parameters", variant] if variant != "baseline" else []
                families = READ_FAMILIES
                if args.baseline and variant != "per-robot":
                    families += "," + CONTROL_FAMILIES
                rows = run_csv(directory / executable,
                               ["--model", model, "--family", families, *common, *parameters],
                               cpulist=cpulist)
                for row in rows:
                    if keep(row):
                        times[variant][key(row)].append(float(row["ns_per_robot"]))
                        checksums[variant][key(row)] = row["checksum"]
        print(f"{executable}: round {round_index + 1}/{args.rounds} done", file=sys.stderr, flush=True)
    return times, checksums


def percent(new, old):
    return 100.0 * (new / old - 1.0)


def summarize(name, times, checksums, output, has_baseline):
    ref_name = "baseline" if has_baseline else "shared"
    compare_variants = ("shared", "per-robot") if has_baseline else ("per-robot",)
    rows = []
    mismatches = []
    for row_key, ref_times in times[ref_name].items():
        precision = row_key[3]
        for variant in compare_variants:
            if row_key in checksums[variant] and not checksums_match(
                    checksums[variant][row_key], checksums[ref_name][row_key], precision):
                mismatches.append((variant, row_key, checksums[ref_name][row_key],
                                   checksums[variant][row_key]))
        ref_best = min(ref_times)
        spread = percent(max(ref_times), ref_best)
        shared = min(times["shared"][row_key]) if row_key in times["shared"] else None
        per_robot = min(times["per-robot"][row_key]) if row_key in times["per-robot"] else None
        rows.append((row_key, ref_best, spread, shared, per_robot))

    with open(output / f"{name}_rows.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        if has_baseline:
            writer.writerow(["family", "model", "pose", "precision", "scenario", "backend",
                             "robots", "algorithm", "mode", "baseline_ns_per_robot",
                             "baseline_spread_percent", "shared_percent", "per_robot_percent"])
            for row_key, ref_best, spread, shared, per_robot in rows:
                writer.writerow([*row_key, f"{ref_best:.2f}", f"{spread:.2f}",
                                 "" if shared is None else f"{percent(shared, ref_best):.2f}",
                                 "" if per_robot is None else f"{percent(per_robot, ref_best):.2f}"])
        else:
            writer.writerow(["family", "model", "pose", "precision", "scenario", "backend",
                             "robots", "algorithm", "mode", "shared_ns_per_robot",
                             "per_robot_ns_per_robot", "shared_spread_percent",
                             "per_robot_percent"])
            for row_key, ref_best, spread, shared, per_robot in rows:
                writer.writerow([*row_key, f"{ref_best:.2f}",
                                 "" if per_robot is None else f"{per_robot:.2f}",
                                 f"{spread:.2f}",
                                 "" if per_robot is None else f"{percent(per_robot, ref_best):.2f}"])

    groups = defaultdict(lambda: ([], [], []))
    for row_key, ref_best, spread, shared, per_robot in rows:
        family, _, _, precision, _, backend, *_ = row_key
        group = groups[(backend, precision, family)]
        group[0].append(spread)
        if has_baseline and shared is not None:
            group[1].append(percent(shared, ref_best))
        if per_robot is not None:
            group[2].append(percent(per_robot, ref_best))

    def describe(values):
        if not values:
            return "n/a"
        return f"{statistics.median(values):+6.1f}% [{min(values):+6.1f}, {max(values):+6.1f}]"

    lines = []
    if has_baseline:
        lines.append(f"\n{name}: time per robot against baseline: median [min, max] over rows; "
                     "spread is baseline slowest over fastest")
        lines.append(f"{'backend':10s} {'precision':9s} {'family':15s} {'rows':>4s} {'spread':>7s}  "
                     f"{'shared':28s} {'per-robot':28s}")
        for (backend, precision, family), (spreads, shared, per_robot) in sorted(groups.items()):
            lines.append(f"{backend:10s} {precision:9s} {family:15s} {len(spreads):4d} "
                         f"{statistics.median(spreads):6.1f}%  {describe(shared):28s} "
                         f"{describe(per_robot):28s}")
    else:
        lines.append(f"\n{name}: per-robot vs shared time per robot: median [min, max] over rows; "
                     "spread is shared slowest over fastest")
        lines.append(f"{'backend':10s} {'precision':9s} {'family':15s} {'rows':>4s} {'spread':>7s}  "
                     f"{'per-robot vs shared':28s}")
        for (backend, precision, family), (spreads, _, per_robot) in sorted(groups.items()):
            lines.append(f"{backend:10s} {precision:9s} {family:15s} {len(spreads):4d} "
                         f"{statistics.median(spreads):6.1f}%  {describe(per_robot):28s}")
    lines.append(f"{name}: checksum mismatches: {len(mismatches)}")
    for variant, row_key, a, b in mismatches[:20]:
        lines.append(f"  {variant}: {row_key} ({a} vs {b})")
    text = "\n".join(lines)
    print(text)
    return len(mismatches), text


def collect_joint_dynamics(args, output):
    """Interleave none / on-model / per-robot joint dynamics on SIMD and CUDA."""
    variants = (
        ("none", ["--joint-dynamics", "off", "--parameters", "shared"]),
        ("on-model", ["--joint-dynamics", "on", "--parameters", "shared"]),
        ("per-robot", ["--joint-dynamics", "on", "--parameters", "per-robot"]),
    )
    rows_out = []
    mismatches = 0
    targets = []
    if args.only != "cuda" and (args.build / "articulus_benchmarks").is_file():
        targets.append(("SIMD", "articulus_benchmarks", args.host_cpus,
                        ["--backends", "simd", "--threads", str(args.host_threads),
                         "--robots", "2048", "--sample-ms", "5"]))
    if args.only != "host" and (args.build / "articulus_cuda_benchmarks").is_file():
        targets.append(("CUDA", "articulus_cuda_benchmarks", args.cuda_cpu,
                        ["--robots", "4096,8192", "--sample-ms", "2"]))

    for label, exe, cpulist, extra in targets:
        times = {v[0]: defaultdict(list) for v in variants}
        checksums = {v[0]: {} for v in variants}
        for round_index in range(args.rounds):
            for model in JOINT_DYNAMICS_MODELS:
                for vname, vflags in variants:
                    res = run_csv(
                        args.build / exe,
                        ["--model", model, "--pose", "nominal", "--merge-fixed", "on",
                         "--family", "dynamics,vjp", "--rows", JOINT_DYNAMICS_ROWS,
                         "--precision", "double", "--samples", "3", "--warmup-ms", "5",
                         *extra, *vflags],
                        cpulist=cpulist,
                    )
                    for r in res:
                        if r["mode"] != "compute":
                            continue
                        if label == "SIMD" and not r["backend"].startswith("SIMD"):
                            continue
                        rk = (label, r["model"], r["robots"], r["algorithm"])
                        times[vname][rk].append(float(r["ns_per_robot"]))
                        checksums[vname][rk] = r["checksum"]
            print(f"joint-dynamics ({label}): round {round_index + 1}/{args.rounds} done",
                  file=sys.stderr, flush=True)
        for rk in sorted(times["none"]):
            t_none = min(times["none"][rk])
            t_model = min(times["on-model"][rk])
            t_per = min(times["per-robot"][rk])
            if not checksums_match(checksums["on-model"][rk], checksums["per-robot"][rk], "double"):
                mismatches += 1
            rows_out.append((*rk, f"{t_none:.2f}", f"{t_model:.2f}", f"{t_per:.2f}",
                             f"{percent(t_model, t_none):.2f}",
                             f"{percent(t_per, t_model):.2f}"))

    with open(output / "joint_dynamics_rows.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["backend", "model", "robots", "algorithm", "none_ns", "on_model_ns",
                         "per_robot_ns", "on_model_vs_none_percent",
                         "per_robot_vs_on_model_percent"])
        writer.writerows(rows_out)

    lines = ["\njoint-dynamics (armature + damping + friction, double):"]
    lines.append(f"{'backend':6s} {'model':6s} {'robots':>6s} {'algorithm':10s} "
                 f"{'none':>8s} {'on-model':>9s} {'per-robot':>10s} {'per/mod':>8s}")
    for r in rows_out:
        lines.append(f"{r[0]:6s} {r[1]:6s} {r[2]:>6s} {r[3]:10s} "
                     f"{float(r[4]):8.1f} {float(r[5]):9.1f} {float(r[6]):10.1f} "
                     f"{float(r[8]):+7.1f}%")
    lines.append(f"joint-dynamics checksum mismatches (on-model vs per-robot): {mismatches}")
    text = "\n".join(lines)
    print(text)
    return mismatches, text


def collect_cost(args, output):
    """Run articulus_parameter_cost and articulus_cuda_parameter_cost for memory & uploads."""
    lines = ["\nmemory and upload cost (4096 robots, double):"]
    if args.only != "cuda" and (args.build / "articulus_parameter_cost").is_file():
        cmd = maybe_pin([str(args.build / "articulus_parameter_cost"),
                         "--model", COST_MODELS, "--pose", "nominal",
                         "--precision", "double", "--robots", "4096",
                         "--threads", str(args.host_threads)], args.host_cpus)
        out = subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE).stdout
        (output / "host_cost.csv").write_text(out)
        lines.append("--- host_cost.csv ---")
        lines.append(out.strip())
    if args.only != "host" and (args.build / "articulus_cuda_parameter_cost").is_file():
        cmd = maybe_pin([str(args.build / "articulus_cuda_parameter_cost"),
                         "--model", COST_MODELS, "--pose", "nominal",
                         "--precision", "double", "--robots", "4096"], args.cuda_cpu)
        out = subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE).stdout
        (output / "cuda_cost.csv").write_text(out)
        lines.append("--- cuda_cost.csv ---")
        lines.append(out.strip())
    text = "\n".join(lines)
    print(text)
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=pathlib.Path, default=None,
                        help="optional pre-feature baseline build directory")
    parser.add_argument("--build", type=pathlib.Path, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--host-robots", default="1024,2048")
    parser.add_argument("--host-threads", type=int, default=8)
    parser.add_argument("--cuda-robots", default="4096,8192")
    parser.add_argument("--host-cpus", default=None, help="optional taskset CPU list for host")
    parser.add_argument("--cuda-cpu", default=None, help="optional taskset CPU for CUDA")
    parser.add_argument("--only", choices=["cuda", "host"])
    parser.add_argument("--no-joint-dynamics", action="store_true")
    parser.add_argument("--no-cost", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    has_baseline = args.baseline is not None
    mismatches = 0
    summary_parts = []
    common = ["--pose", "nominal", "--merge-fixed", "on", "--precision", "both",
              "--samples", "3", "--sample-ms", "2", "--warmup-ms", "5"]

    if args.only != "host" and (args.build / "articulus_cuda_benchmarks").is_file():
        times, checksums = collect(args, "articulus_cuda_benchmarks",
                                   ["--robots", args.cuda_robots, *common],
                                   lambda row: row["mode"] == "compute",
                                   cpulist=args.cuda_cpu)
        m, text = summarize("cuda", times, checksums, args.output_dir, has_baseline)
        mismatches += m
        summary_parts.append(text)

    if args.only != "cuda" and (args.build / "articulus_benchmarks").is_file():
        host_extra = ["--robots", args.host_robots, "--backends", "simd",
                      "--threads", str(args.host_threads), "--sample-ms", "5",
                      "--pose", "nominal", "--merge-fixed", "on", "--precision", "both",
                      "--samples", "3", "--warmup-ms", "5"]
        times, checksums = collect(args, "articulus_benchmarks", host_extra,
                                   lambda row: row["backend"].startswith(("SIMD", "CPU"))
                                   and row["mode"] == "compute",
                                   cpulist=args.host_cpus)
        m, text = summarize("host", times, checksums, args.output_dir, has_baseline)
        mismatches += m
        summary_parts.append(text)

    if not has_baseline and not args.no_joint_dynamics:
        m, text = collect_joint_dynamics(args, args.output_dir)
        mismatches += m
        summary_parts.append(text)

    if not has_baseline and not args.no_cost:
        summary_parts.append(collect_cost(args, args.output_dir))

    (args.output_dir / "summary.txt").write_text("\n\n".join(summary_parts) + "\n")
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
