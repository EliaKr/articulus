#!/usr/bin/env bash
# Run cross_library.py (and run_grid_cpp.py) for every dual-surface library, device, precision and
# thread count of the published comparison, one pinned process each, and store the CSVs.
#
#   scripts/benchmarks/run_cross_library.sh --python VENV/bin/python --articulus BUILD/python \
#       --out cross-results [--libraries "articulus articulus-torch pinocchio frax bard grid grid-cpp"] [--reps 1]
#
# Dual-surface policy:
# - Libraries with both C++ and Python/PyTorch APIs are measured on BOTH surfaces:
#     * Articulus: C++ (run_benchmarks.sh) + native Python (`articulus`: Python-SIMD*, Python-CUDA-*)
#                  + PyTorch (`articulus-torch`: torch-CPU*, torch-CUDA-*). Measured once here and
#                  reused in both cross-library tables and docs/benchmarks/python.md (pair with
#                  `run_benchmarks.sh --overhead-extra-only` to avoid duplicate runs).
#     * Pinocchio: C++ (run_benchmarks.sh) + Python (`pinocchio`: Pinocchio-Python*, CPU double only).
#     * GRiD:      pure C++/CUDA (`grid-cpp` via run_grid_cpp.py: GRiD-C++-CUDA-*) + PyTorch (`grid`:
#                  GRiD-CUDA-*).
# - Python-only libraries keep their Python path: `frax` (JAX) and `bard` (PyTorch).
#
# Each process is pinned to the same CPU list as the matching C++ set (1 thread: --core; 8: 0-7;
# 16: 0-15) and writes OUT/rep<K>/<name>.csv and a .log next to it.
set -euo pipefail

python=""
articulus=""
out_dir=""
libraries="articulus articulus-torch pinocchio frax bard grid grid-cpp"
reps=1
core=1
thread_sets=("8:0-7" "16:0-15")
threaded_sample_ms=5
extra=()

usage() {
    sed -n '2,/^set /{/^#/p}' "$0" | sed 's/^# \{0,1\}//'
    echo
    echo "options: --python PATH --articulus DIR --out DIR [--libraries LIST] [--reps N]"
    echo "         [--core N (default $core)] [--thread-sets 'THREADS:CPULIST ...']"
    echo "         [--threaded-sample-ms X (default $threaded_sample_ms; threaded CPU sweeps)]"
    echo "         [-- EXTRA cross_library.py / run_grid_cpp.py ARGUMENTS]"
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
        --threaded-sample-ms) threaded_sample_ms="$2"; shift 2 ;;
        --) shift; extra=("$@"); break ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done
[[ -n "$python" && -n "$articulus" && -n "$out_dir" ]] || { usage >&2; exit 2; }

script_dir="$(dirname "$0")"
script="$script_dir/cross_library.py"
grid_cpp_script="$script_dir/run_grid_cpp.py"
models="$(PYTHONPATH="$script_dir" "$python" -c \
    'from cross_library import VARIANTS; print(*VARIANTS)')"
mkdir -p "$out_dir"
{
    echo "date: $(date -Is)"
    echo "git: $(git -C "$script_dir" rev-parse --short HEAD 2>/dev/null || echo unknown)"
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
    echo "libraries: $libraries"
    echo "extra arguments: ${extra[*]}"
} > "$out_dir/meta.txt"

run_with() {  # run_with SCRIPT NAME CPULIST ARGS...
    local runner="$1" name="$2" cpus="$3"; shift 3
    local dir="$out_dir/rep$rep"
    mkdir -p "$dir"
    echo "[$(date +%T)] rep $rep: $name"
    local start=$(date +%s)
    if PYTHONPATH="$articulus${PYTHONPATH:+:$PYTHONPATH}" taskset -c "$cpus" \
        "$python" -W ignore "$runner" "$@" "${extra[@]}" --csv "$dir/$name.csv" \
        > "$dir/$name.log" 2>&1; then
        local mismatches=$(grep -c "status=mismatch" "$dir/$name.log" || true) note=""
        [[ "$mismatches" != 0 ]] && note=" ($mismatches float check mismatches, see $dir/$name.log)"
        echo "rep $rep $name: $(( $(date +%s) - start )) s$note" >> "$out_dir/meta.txt"
    else
        echo "rep $rep $name: FAILED after $(( $(date +%s) - start )) s (see $dir/$name.log)" \
            | tee -a "$out_dir/meta.txt"
    fi
}

run() {  # run NAME CPULIST ARGS...
    run_with "$script" "$@"
}

for rep in $(seq 1 "$reps"); do
    for library in $libraries; do
        if [[ "$library" == grid-cpp ]]; then
            for precision in float double; do
                for model in $models; do
                    run_with "$grid_cpp_script" "grid-cpp-cuda-$precision-$model" "$core" \
                        --precision "$precision" --models "$model"
                done
            done
            continue
        fi
        if [[ "$library" != grid ]]; then
            run "$library-cpu-double-1t" "$core" --library "$library" --device cpu \
                --precision double --threads 1
            for set in "${thread_sets[@]}"; do
                threads="${set%%:*}"
                run "$library-cpu-double-${threads}t" "${set#*:}" --library "$library" \
                    --device cpu --precision double --threads "$threads" \
                    --sample-ms "$threaded_sample_ms" \
                    --robots 16 64 128 200 512 1024 2000 4096
            done
        fi
        if [[ "$library" != pinocchio ]]; then
            for precision in float double; do
                if [[ "$library" == grid ]]; then
                    # GRiD keeps a robot's device workspaces (sized for the largest batch) until
                    # the process exits: one process per model, or the later models run out.
                    for model in $models; do
                        run "$library-cuda-$precision-$model" "$core" --library "$library" \
                            --device cuda --precision "$precision" --models "$model"
                    done
                else
                    run "$library-cuda-$precision" "$core" --library "$library" --device cuda \
                        --precision "$precision"
                fi
            done
        fi
    done
done
echo "[$(date +%T)] done: $out_dir"
