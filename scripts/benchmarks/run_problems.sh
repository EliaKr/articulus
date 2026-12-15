#!/usr/bin/env bash
# Run whole-problem benchmarks across BOTH C++/CUDA and Python/PyTorch surfaces for every library,
# device, precision and thread count of the published problem set, one pinned process each, store
# the CSVs and check every backend's outputs against the double-precision reference.
#
#   scripts/benchmarks/run_problems.sh --python VENV/bin/python --articulus BUILD/python \
#       --out problem-results \
#       [--libraries "articulus articulus-cpp articulus-jax pinocchio pinocchio-cpp frax bard grid grid-cpp"] \
#       [--build-dir BUILD] [--reps 1]
#
# Multi-surface policy:
# - Articulus: Python/PyTorch (`articulus` via problem_benchmark.py: SIMD*, CPU*, CUDA-f32/f64),
#              JAX (`articulus-jax` via problem_benchmark.py: JAX-CPU*, JAX-CUDA-f32/f64),
#              AND pure C++/CUDA (`articulus-cpp` via run_cpp_problems.py: SIMD-C++*, CPU-C++*,
#              CUDA-C++-f32/f64).
# - Pinocchio: Python (`pinocchio`: Pinocchio*) AND pure C++ (`pinocchio-cpp`: Pinocchio-C++*).
# - GRiD:      PyTorch (`grid`: GRiD-CUDA-f32/f64) AND pure C++/CUDA (`grid-cpp` via
#              run_grid_cpp_problems.py: GRiD-C++-CUDA-f32/f64).
# - Python-only libraries: `frax` (JAX) and `bard` (PyTorch).
#
# Each process is pinned like the matching C++ set (1 thread: --core; 8: 0-7; 16: 0-15) and writes
# OUT/rep<K>/<name>.csv and .log; the outputs of the checked batch sizes go to OUT/rep<K>/outputs,
# and OUT/rep<K>/check.log has the comparison across all C++ and Python backends.
set -euo pipefail

python=""
articulus=""
build_dir=""
out_dir=""
libraries="articulus articulus-cpp articulus-jax pinocchio pinocchio-cpp frax bard grid grid-cpp"
reps=1
core=1
thread_sets=("8:0-7" "16:0-15")
resume=0
extra=()

usage() {
    sed -n '2,/^set /{/^#/p}' "$0" | sed 's/^# \{0,1\}//'
    echo
    echo "options: --python PATH --articulus DIR --out DIR [--build-dir DIR (default parent of --articulus)]"
    echo "         [--libraries LIST] [--reps N] [--core N (default $core)]"
    echo "         [--thread-sets 'THREADS:CPULIST ...'] [--resume]"
    echo "         [-- EXTRA problem_benchmark.py ARGUMENTS]"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --python) python="$2"; shift 2 ;;
        --articulus) articulus="$2"; shift 2 ;;
        --build-dir) build_dir="$2"; shift 2 ;;
        --out) out_dir="$2"; shift 2 ;;
        --libraries) libraries="$2"; shift 2 ;;
        --reps) reps="$2"; shift 2 ;;
        --core) core="$2"; shift 2 ;;
        --thread-sets) read -r -a thread_sets <<< "$2"; shift 2 ;;
        --resume) resume=1; shift ;;
        --) shift; extra=("$@"); break ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done
[[ -n "$python" && -n "$articulus" && -n "$out_dir" ]] || { usage >&2; exit 2; }
[[ -n "$build_dir" ]] || build_dir="$(dirname "$articulus")"

script_dir="$(dirname "$0")"
script="$script_dir/problem_benchmark.py"
cpp_script="$script_dir/run_cpp_problems.py"
grid_cpp_script="$script_dir/run_grid_cpp_problems.py"
models="$(PYTHONPATH="$script_dir" "$python" -c 'from problems.spec import MODELS; print(*MODELS)')"
mkdir -p "$out_dir"
if (( resume )) && [[ -f "$out_dir/meta.txt" ]]; then
    echo "--- resumed: $(date -Is) ---" >> "$out_dir/meta.txt"
else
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
        echo "build_dir: $build_dir"
        echo "extra arguments: ${extra[*]}"
    } > "$out_dir/meta.txt"
fi

run_with() {  # run_with SCRIPT NAME CPULIST ARGS...
    local runner="$1" name="$2" cpus="$3"; shift 3
    local dir="$out_dir/rep$rep"
    mkdir -p "$dir"
    local marker="$dir/.done-$name"
    if (( resume )) && [[ -f "$marker" ]]; then
        echo "[$(date +%T)] rep $rep: $name (cached, skipping)"
        return 0
    fi
    echo "[$(date +%T)] rep $rep: $name"
    local start=$(date +%s)
    if PYTHONPATH="$articulus${PYTHONPATH:+:$PYTHONPATH}" taskset -c "$cpus" \
        "$python" -W ignore "$runner" "$@" "${extra[@]}" --out "$dir" \
        > "$dir/$name.log" 2>&1; then
        : > "$marker"
        sync "$marker" 2>/dev/null || true
        echo "rep $rep $name: $(( $(date +%s) - start )) s" >> "$out_dir/meta.txt"
    else
        echo "rep $rep $name: FAILED after $(( $(date +%s) - start )) s (see $dir/$name.log)" \
            | tee -a "$out_dir/meta.txt"
    fi
}

run() {  # run NAME CPULIST ARGS...
    run_with "$script" "$@"
}

cpu_runs() {  # cpu_runs SCRIPT LIBRARY NAME_PREFIX NAME_SUFFIX ARGS...
    local runner="$1" library="$2" prefix="$3" suffix="$4"; shift 4
    run_with "$runner" "$prefix-cpu-1t$suffix" "$core" --library "$library" --device cpu --threads 1 "$@"
    for set in "${thread_sets[@]}"; do
        local threads="${set%%:*}"
        run_with "$runner" "$prefix-cpu-${threads}t$suffix" "${set#*:}" --library "$library" --device cpu \
            --threads "$threads" --robots 16 64 128 200 512 1024 2000 4096 "$@"
    done
}

for rep in $(seq 1 "$reps"); do
    for library in $libraries; do
        case "$library" in
            articulus)
                cpu_runs "$script" articulus articulus "" --scheme simd
                cpu_runs "$script" articulus articulus -loop --scheme loop
                for precision in float double; do
                    run "articulus-cuda-$precision" "$core" --library articulus \
                        --device cuda --precision "$precision"
                done
                ;;
            articulus-cpp)
                cpu_runs "$cpp_script" articulus articulus-cpp "" --scheme simd --build-dir "$build_dir"
                cpu_runs "$cpp_script" articulus articulus-cpp -loop --scheme loop --build-dir "$build_dir"
                if [[ -x "$build_dir/articulus_cuda_problem_benchmarks" ]]; then
                    for precision in float double; do
                        run_with "$cpp_script" "articulus-cpp-cuda-$precision" "$core" \
                            --library articulus --device cuda --precision "$precision" \
                            --build-dir "$build_dir"
                    done
                fi
                ;;
            pinocchio)
                cpu_runs "$script" pinocchio pinocchio ""
                ;;
            pinocchio-cpp)
                cpu_runs "$cpp_script" pinocchio pinocchio-cpp "" --build-dir "$build_dir"
                ;;
            grid)
                for precision in float double; do
                    # GRiD keeps a robot's device workspaces (sized for the largest batch)
                    # until the process exits: one process per model.
                    for model in $models; do
                        run "grid-cuda-$precision-$model" "$core" --library grid \
                            --device cuda --precision "$precision" --models "$model" \
                            --tag "$model"
                    done
                done
                ;;
            grid-cpp)
                for precision in float double; do
                    for model in $models; do
                        run_with "$grid_cpp_script" "grid-cpp-cuda-$precision-$model" "$core" \
                            --precision "$precision" --models "$model" --tag "$model" \
                            --build-dir "$build_dir"
                    done
                done
                ;;
            articulus-jax|frax|bard)
                cpu_runs "$script" "$library" "$library" ""
                for precision in float double; do
                    run "$library-cuda-$precision" "$core" --library "$library" --device cuda \
                        --precision "$precision"
                done
                ;;
            *)
                echo "unknown library in --libraries: $library" >&2
                exit 2
                ;;
        esac
    done
    if (( resume )) && [[ -f "$out_dir/rep$rep/.done-check" ]]; then
        echo "[$(date +%T)] rep $rep: output check (cached, skipping)"
    elif PYTHONPATH="$articulus${PYTHONPATH:+:$PYTHONPATH}" "$python" "$script" \
        --check "$out_dir/rep$rep" > "$out_dir/rep$rep/check.log" 2>&1; then
        : > "$out_dir/rep$rep/.done-check"
        sync "$out_dir/rep$rep/.done-check" 2>/dev/null || true
    else
        echo "rep $rep: output check FAILED (see $out_dir/rep$rep/check.log)" | tee -a "$out_dir/meta.txt"
    fi
done
echo "[$(date +%T)] done: $out_dir"
