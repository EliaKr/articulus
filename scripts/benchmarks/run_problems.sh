#!/usr/bin/env bash
# Run problem_benchmark.py for every library, device, precision and thread count of the
# published problem set, one pinned process each, store the CSVs and check the outputs.
#
#   scripts/benchmarks/run_problems.sh --python VENV/bin/python --articulus BUILD/python \
#       --out problem-results [--libraries "articulus pinocchio frax bard grid"] [--reps 1]
#
# CPU in double on 1, 8 and 16 threads (the threaded runs from 16 robots on, as the C++ loop
# rows): Articulus SIMD and CPU loops, Pinocchio, frax, Bard; CUDA in float and double:
# Articulus, frax, Bard, GRiD. Each process is pinned like the matching C++ set (1 thread:
# --core; 8: 0-7; 16: 0-15) and writes OUT/rep<K>/<name>.csv and .log; the outputs of the
# checked batch sizes go to OUT/rep<K>/outputs, and OUT/rep<K>/check.log has the comparison.
# --articulus is the build's python directory: the Articulus package and the benchmarks'
# _articulus_loops module (ARTICULUS_BUILD_BENCHMARKS=ON).
set -euo pipefail

python=""
articulus=""
out_dir=""
libraries="articulus pinocchio frax bard grid"
reps=1
core=1
thread_sets=("8:0-7" "16:0-15")
extra=()

usage() {
    sed -n '2,/^set /{/^#/p}' "$0" | sed 's/^# \{0,1\}//'
    echo
    echo "options: --python PATH --articulus DIR --out DIR [--libraries LIST] [--reps N]"
    echo "         [--core N (default $core)] [--thread-sets 'THREADS:CPULIST ...']"
    echo "         [-- EXTRA problem_benchmark.py ARGUMENTS]"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --python) python="$2"; shift 2 ;;
        --articulus) articulus="$2"; shift 2 ;;
        --out) out_dir="$2"; shift 2 ;;
        --libraries) libraries="$2"; shift 2 ;;
        --reps) reps="$2"; shift 2 ;;
        --core) core="$2"; shift 2 ;;
        --thread-sets) read -r -a thread_sets <<< "$2"; shift 2 ;;
        --) shift; extra=("$@"); break ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done
[[ -n "$python" && -n "$articulus" && -n "$out_dir" ]] || { usage >&2; exit 2; }

script="$(dirname "$0")/problem_benchmark.py"
models="$(PYTHONPATH="$(dirname "$0")" "$python" -c 'from problems.spec import MODELS; print(*MODELS)')"
mkdir -p "$out_dir"
{
    echo "date: $(date -Is)"
    echo "git: $(git -C "$(dirname "$0")" rev-parse --short HEAD 2>/dev/null || echo unknown)"
    echo "cpu: $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | sed 's/.*: //')"
    echo "gpu: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null || echo none)"
    echo "python: $("$python" --version 2>&1)"
    "$python" - <<'EOF' 2>/dev/null || true
import importlib.metadata as m
for name in ("pin", "frax", "jax", "jaxlib", "bard", "torch", "grid-rbd"):
    try:
        print(f"{name}: {m.version(name)}")
    except m.PackageNotFoundError:
        pass
EOF
    echo "extra arguments: ${extra[*]}"
} > "$out_dir/meta.txt"

run() {  # run NAME CPULIST ARGS...
    local name="$1" cpus="$2"; shift 2
    local dir="$out_dir/rep$rep"
    mkdir -p "$dir"
    echo "[$(date +%T)] rep $rep: $name"
    local start=$(date +%s)
    if PYTHONPATH="$articulus${PYTHONPATH:+:$PYTHONPATH}" taskset -c "$cpus" \
        "$python" -W ignore "$script" "$@" "${extra[@]}" --out "$dir" \
        > "$dir/$name.log" 2>&1; then
        echo "rep $rep $name: $(( $(date +%s) - start )) s" >> "$out_dir/meta.txt"
    else
        echo "rep $rep $name: FAILED after $(( $(date +%s) - start )) s (see $dir/$name.log)" \
            | tee -a "$out_dir/meta.txt"
    fi
}

cpu_runs() {  # cpu_runs LIBRARY NAME_SUFFIX ARGS...
    local library="$1" suffix="$2"; shift 2
    run "$library-cpu-1t$suffix" "$core" --library "$library" --device cpu --threads 1 "$@"
    for set in "${thread_sets[@]}"; do
        local threads="${set%%:*}"
        run "$library-cpu-${threads}t$suffix" "${set#*:}" --library "$library" --device cpu \
            --threads "$threads" --robots 16 64 128 200 512 1024 2000 4096 "$@"
    done
}

for rep in $(seq 1 "$reps"); do
    for library in $libraries; do
        case "$library" in
            articulus) cpu_runs articulus "" --scheme simd
                       cpu_runs articulus -loop --scheme loop ;;
            grid) ;;
            *) cpu_runs "$library" "" ;;
        esac
        if [[ "$library" != pinocchio ]]; then
            for precision in float double; do
                if [[ "$library" == grid ]]; then
                    # GRiD keeps a robot's device workspaces (sized for the largest batch)
                    # until the process exits: one process per model.
                    for model in $models; do
                        run "$library-cuda-$precision-$model" "$core" --library "$library" \
                            --device cuda --precision "$precision" --models "$model" \
                            --tag "$model"
                    done
                else
                    run "$library-cuda-$precision" "$core" --library "$library" --device cuda \
                        --precision "$precision"
                fi
            done
        fi
    done
    PYTHONPATH="$articulus${PYTHONPATH:+:$PYTHONPATH}" "$python" "$script" \
        --check "$out_dir/rep$rep" > "$out_dir/rep$rep/check.log" 2>&1 \
        || echo "rep $rep: output check FAILED (see $out_dir/rep$rep/check.log)" | tee -a "$out_dir/meta.txt"
done
echo "[$(date +%T)] done: $out_dir"
