#!/usr/bin/env bash
# Run the Articulus benchmark families several times and store the raw CSV output.
#
#   scripts/benchmarks/run_benchmarks.sh --build-dir build --out bench-results [--reps 7]
#
# Every repetition runs the host families of articulus_benchmarks (dynamics, derivatives,
# jvp + vjp, kinematics, jacobian, center_of_mass) and every family of
# articulus_cuda_benchmarks (float and double, simulation rollouts included) as seven
# concurrent processes, each pinned to its own core with taskset (when available), then
# the host simulation family on its own on the first core (a rollout is ~10x more
# expensive per call and competing for that core would only add noise). Each process
# writes bench-results/rep<K>/<name>.csv; scripts/benchmarks/make_tables.py turns the
# directory into docs/benchmarks.md (and checks that every backend's checksums agree).
# Use --sequential for the most conservative timing (slower).
set -euo pipefail

build_dir=""
out_dir=""
reps=7
cores=(1 2 3 4 5 6 7)
sequential=0
robots_host=32
robots_cuda=4096
host_warmup=2000
host_iterations=10000
cuda_warmup=100
cuda_iterations=300
sim_warmup=10
sim_iterations=100
sim_steps=100
cuda_sim_warmup=3
cuda_sim_iterations=10
state_args=()

usage() {
    sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
    echo "options: --build-dir DIR --out DIR [--reps N] [--cores 'A B C D E F G'] [--sequential]"
    echo "         [--host-robots N] [--cuda-robots N] [--host-iterations N] [--cuda-iterations N]"
    echo "         [--sim-iterations N] [--cuda-sim-iterations N] [--sim-steps N]"
    echo "         [--state fixed|random] [--seed N]"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --build-dir) build_dir="$2"; shift 2 ;;
        --out) out_dir="$2"; shift 2 ;;
        --reps) reps="$2"; shift 2 ;;
        --cores) read -r -a cores <<< "$2"; shift 2 ;;
        --sequential) sequential=1; shift ;;
        --host-robots) robots_host="$2"; shift 2 ;;
        --cuda-robots) robots_cuda="$2"; shift 2 ;;
        --host-iterations) host_iterations="$2"; shift 2 ;;
        --cuda-iterations) cuda_iterations="$2"; shift 2 ;;
        --sim-iterations) sim_iterations="$2"; shift 2 ;;
        --cuda-sim-iterations) cuda_sim_iterations="$2"; shift 2 ;;
        --sim-steps) sim_steps="$2"; shift 2 ;;
        --state) state_args+=(--state "$2"); shift 2 ;;
        --seed) state_args+=(--seed "$2"); shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done
[[ -n "$build_dir" && -n "$out_dir" ]] || { usage >&2; exit 2; }
if (( reps < 5 )); then
    echo "warning: fewer than 5 repetitions give unreliable medians and percentiles" >&2
fi
if (( ${#cores[@]} < 7 )); then
    echo "--cores needs 7 cores (one per concurrent process)" >&2
    exit 2
fi

pin() {  # pin CORE COMMAND...
    local core="$1"; shift
    if command -v taskset >/dev/null 2>&1; then taskset -c "$core" "$@"; else "$@"; fi
}

host="$build_dir/articulus_benchmarks"
cuda="$build_dir/articulus_cuda_benchmarks"
[[ -x "$host" ]] || { echo "missing $host (configure with ARTICULUS_BUILD_BENCHMARKS=ON)" >&2; exit 2; }
have_cuda=0
[[ -x "$cuda" ]] && have_cuda=1

common=(--model all --pose all --merge-fixed on --output csv "${state_args[@]}")
host_args=("${common[@]}" --robots "$robots_host" --threads 1 --warmup "$host_warmup" --iterations "$host_iterations")
cuda_args=("${common[@]}" --robots "$robots_cuda" --warmup "$cuda_warmup" --iterations "$cuda_iterations" --precision both
    --simulation-steps "$sim_steps" --simulation-warmup "$cuda_sim_warmup" --simulation-iterations "$cuda_sim_iterations")
sim_args=("${common[@]}" --family simulation --robots "$robots_host" --threads 1
    --simulation-steps "$sim_steps" --simulation-warmup "$sim_warmup" --simulation-iterations "$sim_iterations")

# name:families for the concurrent host processes.
host_groups=(dynamics:dynamics derivatives:derivatives products:jvp,vjp kinematics:kinematics
    jacobian:jacobian com:center_of_mass)

mkdir -p "$out_dir"
{
    echo "date: $(date -Is)"
    echo "git: $(git -C "$(dirname "$0")" rev-parse --short HEAD 2>/dev/null || echo unknown)$(git -C "$(dirname "$0")" diff --quiet HEAD 2>/dev/null || echo ' (+ uncommitted changes)')"
    echo "cpu: $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | sed 's/.*: //')"
    echo "kernel: $(uname -sr)"
    echo "gpu: $(nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.mem --format=csv,noheader 2>/dev/null || echo none)"
    echo "compiler: $(grep -m1 CMAKE_CXX_COMPILER: "$build_dir/CMakeCache.txt" 2>/dev/null | sed 's/.*=//')"
    echo "repetitions: $reps"
    echo "host args: ${host_args[*]}"
    echo "cuda args: ${cuda_args[*]}"
    echo "sim args: ${sim_args[*]}"
    echo "cores: ${cores[*]} sequential=$sequential"
} > "$out_dir/meta.txt"

for rep in $(seq 1 "$reps"); do
    dir="$out_dir/rep$rep"
    mkdir -p "$dir"
    echo "load before rep $rep: $(cut -d' ' -f1-3 /proc/loadavg)" >> "$out_dir/meta.txt"
    echo "[$(date +%T)] repetition $rep/$reps"
    pids=()
    index=0
    for group in "${host_groups[@]}"; do
        name="${group%%:*}"
        core="${cores[$index]}"
        (( sequential )) && core="${cores[0]}"
        if (( sequential )); then
            pin "$core" "$host" --family "${group#*:}" "${host_args[@]}" > "$dir/$name.csv"
        else
            pin "$core" "$host" --family "${group#*:}" "${host_args[@]}" > "$dir/$name.csv" &
            pids+=($!)
        fi
        index=$((index + 1))
    done
    if (( have_cuda )); then
        if (( sequential )); then
            pin "${cores[0]}" "$cuda" "${cuda_args[@]}" > "$dir/cuda.csv"
        else
            pin "${cores[6]}" "$cuda" "${cuda_args[@]}" > "$dir/cuda.csv" &
            pids+=($!)
        fi
    fi
    for pid in "${pids[@]}"; do
        wait "$pid"
    done
    pin "${cores[0]}" "$host" "${sim_args[@]}" > "$dir/simulation.csv"
done
echo "[$(date +%T)] done: $out_dir"
