#!/usr/bin/env python3
"""Measure how SIMD time per robot changes with batch size.

Runs the RNEA and ABA benchmarks at increasing batch sizes, single threaded and
pinned to one core, and prints a markdown table of the median SIMD compute time
per robot over several repetitions. It exists because the main report fixes the
SIMD batch at 32 robots; this shows what happens away from that operating point.

    scripts/benchmarks/batch_sweep.py --build-dir build --core 2 --reps 5

The table is written to stdout (or --out); per-repetition values go to --csv.
"""

import argparse
import csv
import re
import shutil
import statistics
import subprocess
import sys

LINE = re.compile(r"^SIMD\s+(\d+)\s+(\w+)\s+compute\s+[\d.]+ ns/batch\s+([\d.]+) ns/robot")
DEFAULT_SIZES = "8,32,128,512,1024,2048,4096,16384,65536"
ALGORITHMS = ("rnea", "aba")


def run_once(build_dir, algorithm, robots, core, model, pose):
    iterations = max(20, min(2000, 400000 // robots))
    command = [f"{build_dir}/articulus_{algorithm}_benchmark", "--robots", str(robots),
               "--iterations", str(iterations), "--warmup", str(max(5, iterations // 10)),
               "--model", model, "--pose", pose, "--threads", "1"]
    if core is not None and shutil.which("taskset"):
        command = ["taskset", "-c", str(core)] + command
    output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    for line in output.splitlines():
        match = LINE.match(line)
        if match and int(match.group(1)) == robots and match.group(2).upper() == algorithm.upper():
            return float(match.group(3))
    sys.exit(f"no SIMD compute line for {algorithm} at {robots} robots in:\n{output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build-dir", required=True, help="directory holding the benchmark binaries")
    parser.add_argument("--core", type=int, default=None, help="pin to this CPU core (taskset)")
    parser.add_argument("--reps", type=int, default=5, help="repetitions per point (default 5)")
    parser.add_argument("--model", default="go2")
    parser.add_argument("--pose", default="neutral")
    parser.add_argument("--sizes", default=DEFAULT_SIZES, help="comma-separated robot counts")
    parser.add_argument("--baseline", type=int, default=32,
                        help="robot count the 'vs' column is relative to (default 32)")
    parser.add_argument("--csv", help="write every repetition here")
    parser.add_argument("--out", help="write the markdown table here instead of stdout")
    args = parser.parse_args()
    if args.reps < 3:
        sys.exit("use at least 3 repetitions")

    sizes = [int(part) for part in args.sizes.split(",")]
    samples = {}
    for algorithm in ALGORITHMS:
        for robots in sizes:
            samples[(algorithm, robots)] = [
                run_once(args.build_dir, algorithm, robots, args.core, args.model, args.pose)
                for _ in range(args.reps)]
            print(f"{algorithm} {robots}: {statistics.median(samples[(algorithm, robots)]):.1f}",
                  file=sys.stderr, flush=True)

    def median(algorithm, robots):
        return statistics.median(samples[(algorithm, robots)])

    lines = [f"| Robots | RNEA ns/robot | vs {args.baseline} | ABA ns/robot | vs {args.baseline} |",
             "|---:|---:|---:|---:|---:|"]
    for robots in sizes:
        cells = [f"{robots}"]
        for algorithm in ALGORITHMS:
            value = median(algorithm, robots)
            if args.baseline in sizes:
                relative = f"{100.0 * (value / median(algorithm, args.baseline) - 1.0):+.0f}%"
            else:
                relative = "n/a"
            cells += [f"{value:.1f}", relative]
        lines.append("| " + " | ".join(cells) + " |")
    table = "\n".join(lines) + "\n"
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(table)
    else:
        sys.stdout.write(table)

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["algorithm", "robots", "repetition", "ns_per_robot"])
            for (algorithm, robots), values in samples.items():
                for repetition, value in enumerate(values, 1):
                    writer.writerow([algorithm, robots, repetition, value])


if __name__ == "__main__":
    main()
