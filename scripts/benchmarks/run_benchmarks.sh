#!/usr/bin/env bash
# Run the Articulus benchmark suite several times and store the raw output.
#
#   scripts/benchmarks/run_benchmarks.sh --build-dir build --out bench-results [--reps 7]
#
# For every repetition it runs the RNEA, ABA, CRBA, analytical-derivatives (RNEA-deriv, Minv,
# ABA-deriv), kinematics and center-of-mass / Jacobian-time-derivative host benchmarks and the CUDA
# benchmark (float and double; it times CRBA and the center-of-mass rows too), writing
# bench-results/rep<K>/{rnea,aba,crba,derivatives,kin,com,cuda}.txt, then the multi-step simulation
# benchmark (CPU/CPU-loop/SIMD/Pinocchio rows; the CUDA simulation rows land in the same
# cuda.txt as the other CUDA rows), writing bench-results/rep<K>/simulation.txt.
# scripts/benchmarks/make_tables.py turns that directory into docs/benchmarks.md.
#
# Each benchmark process is pinned to its own core with taskset (when available) and the
# seven host+CUDA processes of a repetition run concurrently, so a full repetition takes as
# long as the slowest one; the simulation benchmark runs afterwards on the first core,
# since a rollout is ~10x more expensive per call than a single RNEA/ABA call and
# competing with the other four processes for that core would only add noise to it. Use
# --sequential for the most conservative timing (slower).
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
    sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
    echo "options: --build-dir DIR --out DIR [--reps N] [--cores 'A B C D E F G'] [--sequential]"
    echo "         [--host-robots N] [--cuda-robots N] [--host-iterations N] [--cuda-iterations N]"
    echo "         [--sim-iterations N] [--cuda-sim-iterations N] [--state fixed|random] [--seed N]"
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

pin() {  # pin CORE COMMAND...
    local core="$1"; shift
    if command -v taskset >/dev/null 2>&1; then taskset -c "$core" "$@"; else "$@"; fi
}

common=(--model all --pose all --merge-fixed on)
host_args=("${common[@]}" --robots "$robots_host" --threads 1 --warmup "$host_warmup" --iterations "$host_iterations" "${state_args[@]}")
# articulus_cuda_benchmark's Simulation rows (see cuda_benchmark.cu's
# run_cuda_simulation) default to --simulation-steps 100 and every scenario, so
# one CUDA process already produces them alongside RNEA/ABA/CRBA/FK/Jacobians;
# no second CUDA process is needed. A rollout costs ~steps times one algorithm
# call, so those rows use their own (small) --simulation-warmup /
# --simulation-iterations instead of the per-call --warmup/--iterations.
cuda_args=("${common[@]}" --robots "$robots_cuda" --warmup "$cuda_warmup" --iterations "$cuda_iterations" --precision both
    --simulation-warmup "$cuda_sim_warmup" --simulation-iterations "$cuda_sim_iterations" "${state_args[@]}")
sim_args=("${common[@]}" --robots "$robots_host" --warmup "$sim_warmup" --iterations "$sim_iterations" --steps "$sim_steps")

mkdir -p "$out_dir"
{
    echo "date: $(date -Is)"
    echo "git: $(git -C "$(dirname "$0")" rev-parse --short HEAD 2>/dev/null || echo unknown)$(git -C "$(dirname "$0")" diff --quiet 2>/dev/null || echo ' (+ uncommitted changes)')"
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

run_one() {  # run_one NAME CORE OUTFILE ARGS...
    local name="$1" core="$2" outfile="$3"; shift 3
    pin "$core" "$build_dir/articulus_${name}_benchmark" "$@" > "$outfile" 2>&1
}

for rep in $(seq 1 "$reps"); do
    dir="$out_dir/rep$rep"
    mkdir -p "$dir"
    echo "load before rep $rep: $(cut -d' ' -f1-3 /proc/loadavg)" >> "$out_dir/meta.txt"
    echo "[$(date +%T)] repetition $rep/$reps"
    if (( sequential )); then
        run_one rnea "${cores[0]}" "$dir/rnea.txt" "${host_args[@]}"
        run_one aba "${cores[0]}" "$dir/aba.txt" "${host_args[@]}"
        run_one crba "${cores[0]}" "$dir/crba.txt" "${host_args[@]}"
        run_one derivatives "${cores[0]}" "$dir/derivatives.txt" "${host_args[@]}"
        run_one kinematics "${cores[0]}" "$dir/kin.txt" "${host_args[@]}"
        run_one com "${cores[0]}" "$dir/com.txt" "${host_args[@]}"
        run_one cuda "${cores[0]}" "$dir/cuda.txt" "${cuda_args[@]}"
    else
        run_one rnea "${cores[0]}" "$dir/rnea.txt" "${host_args[@]}" &
        run_one aba "${cores[1]}" "$dir/aba.txt" "${host_args[@]}" &
        run_one crba "${cores[2]}" "$dir/crba.txt" "${host_args[@]}" &
        run_one derivatives "${cores[3]}" "$dir/derivatives.txt" "${host_args[@]}" &
        run_one kinematics "${cores[4]}" "$dir/kin.txt" "${host_args[@]}" &
        run_one com "${cores[5]}" "$dir/com.txt" "${host_args[@]}" &
        run_one cuda "${cores[6]}" "$dir/cuda.txt" "${cuda_args[@]}" &
        wait
    fi
    # Runs after the parallel group finishes, on its own on core[0]: a
    # rollout is ~10x more expensive per call than one RNEA/ABA call, and it
    # links Pinocchio like rnea/aba/crba do.
    run_one simulation "${cores[0]}" "$dir/simulation.txt" "${sim_args[@]}"
done
echo "[$(date +%T)] done: $out_dir"
