#!/usr/bin/env bash
# Run cross_library.py for every library, device, precision and thread count of the published
# comparison, one pinned process each, and store the CSVs.
#
#   scripts/benchmarks/run_cross_library.sh --python VENV/bin/python --articulus BUILD/python \
#       --out cross-results [--libraries "frax bard grid"] [--reps 1]
#
# Per library: CPU in double on 1, 8 and 16 threads (frax and Bard; the threaded runs from 16
# robots on, as the C++ loop rows), CUDA in float and double (all three). Each process is
# pinned to the same CPU list as the matching C++ set (1 thread: --core; 8: 0-7; 16: 0-15) and
# writes OUT/rep<K>/<library>-<device>-<precision>-<threads>t.csv and a .log next to it.
# The Python environment needs frax (JAX), Bard (PyTorch) and grid_rbd; --articulus is the
# directory holding the Articulus Python package (for the output checks).
set -euo pipefail

python=""
articulus=""
out_dir=""
libraries="frax bard grid"
reps=1
core=1
thread_sets=("8:0-7" "16:0-15")
extra=()

usage() {
    sed -n '2,/^set /{/^#/p}' "$0" | sed 's/^# \{0,1\}//'
    echo
    echo "options: --python PATH --articulus DIR --out DIR [--libraries LIST] [--reps N]"
    echo "         [--core N (default $core)] [--thread-sets 'THREADS:CPULIST ...']"
    echo "         [-- EXTRA cross_library.py ARGUMENTS]"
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

script="$(dirname "$0")/cross_library.py"
models="$(PYTHONPATH="$(dirname "$0")" "$python" -c \
    'from cross_library import VARIANTS; print(*VARIANTS)')"
mkdir -p "$out_dir"
{
    echo "date: $(date -Is)"
    echo "git: $(git -C "$(dirname "$0")" rev-parse --short HEAD 2>/dev/null || echo unknown)"
    echo "cpu: $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | sed 's/.*: //')"
    echo "gpu: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null || echo none)"
    echo "python: $("$python" --version 2>&1)"
    "$python" - <<'EOF' 2>/dev/null || true
import importlib.metadata as m
for name in ("frax", "jax", "jaxlib", "bard", "torch", "grid-rbd"):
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
        "$python" -W ignore "$script" "$@" "${extra[@]}" --csv "$dir/$name.csv" \
        > "$dir/$name.log" 2>&1; then
        local mismatches=$(grep -c "status=mismatch" "$dir/$name.log") note=""
        [[ "$mismatches" != 0 ]] && note=" ($mismatches float check mismatches, see $dir/$name.log)"
        echo "rep $rep $name: $(( $(date +%s) - start )) s$note" >> "$out_dir/meta.txt"
    else
        echo "rep $rep $name: FAILED after $(( $(date +%s) - start )) s (see $dir/$name.log)" \
            | tee -a "$out_dir/meta.txt"
    fi
}

for rep in $(seq 1 "$reps"); do
    for library in $libraries; do
        if [[ "$library" != grid ]]; then
            run "$library-cpu-double-1t" "$core" --library "$library" --device cpu \
                --precision double --threads 1
            for set in "${thread_sets[@]}"; do
                threads="${set%%:*}"
                run "$library-cpu-double-${threads}t" "${set#*:}" --library "$library" \
                    --device cpu --precision double --threads "$threads" \
                    --robots 16 64 128 200 512 1024 2000 4096
            done
        fi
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
    done
done
echo "[$(date +%T)] done: $out_dir"
