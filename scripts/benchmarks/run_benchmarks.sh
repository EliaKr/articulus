#!/usr/bin/env bash
# Run the Articulus benchmark families several times and store the raw CSV output.
#
#   scripts/benchmarks/run_benchmarks.sh --build-dir build --out bench-results [--reps 5]
#
# --profile publish (the default) runs the published set: the dynamics, derivatives, jvp, vjp,
# contacts and centroidal rows of RNEA, ABA, CRBA, Minv, constrained ABA and the centroidal map
# (--rows below), on panda, panda-mimic and go2, g1, talos with fixed and floating base, in both
# poses, over 1-4096 robots. --profile all runs every family and row on every model (the
# regression sweep).
#
# A repetition is a fresh set of processes: what one process cannot average out is its own
# placement in memory (code alignment, cache sets), so the medians are taken over repetitions.
# Every repetition runs up to four phases:
#   1. The single-robot rows (scalar CPU and Pinocchio) of articulus_benchmarks, the families
#      split into six groups run sequentially, alone on the machine and pinned to the first
#      --cores core (matching SIMD 1T's single-core turbo and uncontended L3). In the first
#      --cuda-reps repetitions only (CUDA timings vary far less between processes),
#      articulus_cuda_benchmarks then runs alone over every family, precision and --robots
#      batch size, pinned to the seventh core.
#   2. Alone on the machine, one after another: the SIMD rows of every family over every
#      --robots batch size on 1, 8 and 16 worker threads (--simd-sets), each process pinned to
#      its CPU list. After each threaded set, the same workers run the scalar CPU and Pinocchio
#      over whole batches of 16 robots or more (CPU-<N>T, Pinocchio-<N>T): the dense dynamics and
#      derivatives, the CPU VJPs, and the headline kinematics, Jacobian, COM, constrained-dynamics
#      and centroidal rows, so that every batched speed-up has a threaded CPU baseline.
#      The threaded sets use longer samples (--threaded-sample-ms): their spread between processes
#      is several times that of one thread, and 5 ms samples reduce it where 2 ms do not.
#   3. With --python, alone too: scripts/benchmarks/python_overhead.py pinned to the first --cores
#      core (CPU double; CUDA float and double with a GPU), the same rows from the Python
#      bindings and articulus.torch at 1, 16, 128 and 1024 robots, so that their overhead over
#      the C++ rows comes from the same run (OUT/rep<K>/overhead.csv).
#   4. Once at the end (unless --skip-parameters), alone too: scripts/benchmarks/parameter_overhead.py
#      interleaving shared vs per-robot parameters on SIMD and CUDA, joint-dynamics overhead
#      (armature, damping, friction), and memory/upload cost into OUT/parameters/.
# Phase 1 without CUDA takes well under a minute, so the single-robot rows get more processes:
# the repetitions after --reps, up to --single-reps, run only them.
# Each process writes OUT/rep<K>/<name>.csv; scripts/benchmarks/make_tables.py turns the
# directory into tables (and checks that every backend's checksums agree at every batch size).
# The batched processes allocate workspaces for the largest batch: at 4096 robots a SIMD process
# peaks at about 1.3 GB of host memory and the CUDA process at about 0.7 GB. The loop processes'
# queries on cached kinematics (FramePose, FrameVel*, FrameAcc*, JacobianTree) keep one workspace,
# and for Pinocchio one pinocchio::Data, per robot; their peak has not been measured yet.
set -euo pipefail

build_dir=""
out_dir=""
reps=5
single_reps=10
cuda_reps=2
cores=(1 2 3 4 5 6 7)
simd_sets=("1:1" "8:0-7" "16:0-15")
profile=publish
robots=""
samples=5
sample_ms=2
threaded_sample_ms=5
warmup_ms=10
sim_steps=100
state_args=()
python=""
python_path=""
overhead_extra_only=0
run_parameters=1
resume=0

usage() {
    sed -n '2,/^set /{/^#/p}' "$0" | sed 's/^# \{0,1\}//'
    echo
    echo "options: --build-dir DIR --out DIR [--profile publish|all (default $profile)]"
    echo "         [--reps N (default $reps)]"
    echo "         [--single-reps N (default $single_reps)] [--cuda-reps N (default $cuda_reps)]"
    echo "         [--cores 'A B C D E F G' (default '${cores[*]}': six host groups + CUDA)]"
    echo "         [--simd-sets 'THREADS:CPULIST ...' (default '${simd_sets[*]}')]"
    echo "         [--robots N,N,... (default: publish 1,16,64,128,200,512,1024,2000,4096;"
    echo "          all 1,16,32,64,128,256,512,1024,2048,4096)]"
    echo "         [--samples N (default $samples)] [--sample-ms X (default $sample_ms)]"
    echo "         [--threaded-sample-ms X (default $threaded_sample_ms; the SIMD sets with more than one thread)]"
    echo "         [--warmup-ms X (default $warmup_ms)] [--sim-steps N (default $sim_steps)]"
    echo "         [--seed N (the random pose)]"
    echo "         [--python PATH [--python-path DIR (default BUILD/python)]: the overhead rows]"
    echo "         [--overhead-extra-only: skip the 16 cross-library rows in python_overhead.py (measured once by run_cross_library.sh)]"
    echo "         [--skip-parameters: skip the end-of-run per-robot parameter overhead sweep]"
    echo "         [--resume: skip jobs whose atomic completion marker already exists in --out]"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --build-dir) build_dir="$2"; shift 2 ;;
        --out) out_dir="$2"; shift 2 ;;
        --profile) profile="$2"; shift 2 ;;
        --reps) reps="$2"; shift 2 ;;
        --single-reps) single_reps="$2"; shift 2 ;;
        --cuda-reps) cuda_reps="$2"; shift 2 ;;
        --cores) read -r -a cores <<< "$2"; shift 2 ;;
        --simd-sets) read -r -a simd_sets <<< "$2"; shift 2 ;;
        --robots) robots="$2"; shift 2 ;;
        --samples) samples="$2"; shift 2 ;;
        --sample-ms) sample_ms="$2"; shift 2 ;;
        --threaded-sample-ms) threaded_sample_ms="$2"; shift 2 ;;
        --warmup-ms) warmup_ms="$2"; shift 2 ;;
        --sim-steps) sim_steps="$2"; shift 2 ;;
        --seed) state_args+=(--seed "$2"); shift 2 ;;
        --python) python="$2"; shift 2 ;;
        --python-path) python_path="$2"; shift 2 ;;
        --overhead-extra-only) overhead_extra_only=1; shift ;;
        --skip-parameters) run_parameters=0; shift ;;
        --resume) resume=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done
[[ -n "$build_dir" && -n "$out_dir" ]] || { usage >&2; exit 2; }
case "$profile" in
    publish)
        models=panda,panda-mimic,go2,go2-floating,g1,g1-floating,talos,talos-floating
        families=dynamics,derivatives,jvp,vjp,contacts,centroidal
        rows=(--rows "RNEA,ABA,CRBA,RNEA-deriv,ABA-deriv,Minv,\
RNEA-jvp,ABA-jvp,M-matvec,Minv-matvec,RNEA-deriv+CRBA+matvec,ABA-deriv+matvec,\
RNEA-vjp,ABA-vjp,M-matvec-vjp,Minv-matvec-vjp,RNEA-deriv+CRBA+matvec^T,ABA-deriv+matvec^T,\
Constrained-ABA,Constrained-ABA-jvp,Constrained-ABA-vjp,Constrained-ABA-deriv,\
AG,CMM,CMM-jvp,CMM-vjp,Centroidal-deriv")
        # name:families of the concurrent single-robot processes.
        host_groups=(dynamics:dynamics derivatives:derivatives jvp:jvp vjp:vjp contacts:contacts
            centroidal:centroidal)
        loop_families=$families
        : "${robots:=1,16,64,128,200,512,1024,2000,4096}"
        ;;
    all)
        models=all
        families=""
        rows=()
        # name:families of the concurrent single-robot processes, balanced by their run time
        # (centroidal, the longest, takes ~17 s at the default timing).
        host_groups=(centroidal:centroidal contacts:contacts jacobian:jacobian,simulation
            products:jvp,vjp kinematics:kinematics,center_of_mass dynamics:dynamics,derivatives)
        loop_families=dynamics,derivatives,jvp,vjp,kinematics,jacobian,center_of_mass,contacts,centroidal
        : "${robots:=1,16,32,64,128,256,512,1024,2048,4096}"
        ;;
    *) echo "--profile must be publish or all" >&2; exit 2 ;;
esac
if (( reps < 5 )); then
    echo "warning: fewer than 5 repetitions give unreliable medians and percentiles" >&2
fi
if (( ${#cores[@]} < 7 )); then
    echo "--cores needs 7 cores (six host groups and the CUDA process)" >&2
    exit 2
fi

pin() {  # pin CPULIST COMMAND...
    local cpus="$1"; shift
    if command -v taskset >/dev/null 2>&1; then taskset -c "$cpus" "$@"; else "$@"; fi
}

host="$build_dir/articulus_benchmarks"
cuda="$build_dir/articulus_cuda_benchmarks"
[[ -x "$host" ]] || { echo "missing $host (configure with ARTICULUS_BUILD_BENCHMARKS=ON)" >&2; exit 2; }
have_cuda=0
[[ -x "$cuda" ]] && have_cuda=1

common=(--model "$models" --pose all --merge-fixed on --output csv --samples "$samples"
    --sample-ms "$sample_ms" --warmup-ms "$warmup_ms" --simulation-steps "$sim_steps"
    "${rows[@]}" "${state_args[@]}")
family_args=()
[[ -n "$families" ]] && family_args=(--family "$families")
single_args=("${common[@]}" --robots 1 --threads 1 --backends cpu,pinocchio)
cuda_args=("${common[@]}" "${family_args[@]}" --robots "$robots" --precision both)
simd_args=("${common[@]}" "${family_args[@]}" --robots "$robots" --backends simd)
# The scalar CPU and Pinocchio over a whole batch on the threaded sets' workers (CPU-<N>T,
# Pinocchio-<N>T) at batches of 16 robots or more, for every family with loop rows.
loop_robots=$(tr ',' '\n' <<< "$robots" | awk '$1 >= 16' | paste -sd, -)
loop_args=("${common[@]}" --family "$loop_families" --robots "$loop_robots"
    --backends cpu,pinocchio)

mkdir -p "$out_dir"
if (( resume )) && [[ -f "$out_dir/meta.txt" ]]; then
    echo "--- resumed: $(date -Is) ---" >> "$out_dir/meta.txt"
else
    {
        echo "date: $(date -Is)"
        echo "profile: $profile"
        echo "git: $(git -C "$(dirname "$0")" rev-parse --short HEAD 2>/dev/null || echo unknown)$(git -C "$(dirname "$0")" diff --quiet HEAD 2>/dev/null || echo ' (+ uncommitted changes)')"
        echo "cpu: $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | sed 's/.*: //')"
        echo "kernel: $(uname -sr)"
        echo "gpu: $(nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem --format=csv,noheader 2>/dev/null || echo none)"
        echo "compiler: $(grep -m1 CMAKE_CXX_COMPILER: "$build_dir/CMakeCache.txt" 2>/dev/null | sed 's/.*=//')"
        echo "repetitions: $reps with SIMD, $single_reps with the single-robot rows, $cuda_reps with CUDA"
        echo "single-robot args: ${single_args[*]}"
        echo "single-robot groups: ${host_groups[*]}"
        echo "cuda args: ${cuda_args[*]}"
        echo "simd args: ${simd_args[*]}"
        echo "loop args: ${loop_args[*]}"
        echo "simd sets (threads:cpus): ${simd_sets[*]}, sample ms with threads: $threaded_sample_ms"
        echo "cores: ${cores[*]}"
    } > "$out_dir/meta.txt"
fi

stamp() { date +%s; }
mark_done() { : > "$1"; sync "$1" 2>/dev/null || true; }
is_done_csv() { (( resume )) && [[ -f "$1" && -s "$2" ]]; }
run_csv_atomic() {  # run_csv_atomic MARKER OUT_CSV CMD...
    local marker="$1" target="$2"; shift 2
    local tmp="$target.tmp.$$"
    if "$@" > "$tmp"; then
        mv -f "$tmp" "$target"
        mark_done "$marker"
    else
        rm -f "$tmp"
        return 1
    fi
}

total_reps=$(( reps > single_reps ? reps : single_reps ))
total_reps=$(( total_reps > cuda_reps ? total_reps : cuda_reps ))
for rep in $(seq 1 "$total_reps"); do
    dir="$out_dir/rep$rep"
    mkdir -p "$dir"
    echo "load before rep $rep: $(cut -d' ' -f1-3 /proc/loadavg)" >> "$out_dir/meta.txt"
    echo "[$(date +%T)] repetition $rep/$total_reps: phase 1$( (( rep <= single_reps )) && echo ' single-robot rows (solo)')$( (( have_cuda && rep <= cuda_reps )) && echo ' + CUDA')"
    start=$(stamp)
    for group in "${host_groups[@]}"; do
        (( rep <= single_reps )) || break
        gname="${group%%:*}"
        if is_done_csv "$dir/.done-single-$gname" "$dir/$gname.csv"; then
            echo "[$(date +%T)] repetition $rep/$total_reps: single-$gname (cached, skipping)"
            continue
        fi
        run_csv_atomic "$dir/.done-single-$gname" "$dir/$gname.csv" \
            pin "${cores[0]}" "$host" --family "${group#*:}" "${single_args[@]}"
    done
    if (( have_cuda && rep <= cuda_reps )); then
        if is_done_csv "$dir/.done-cuda" "$dir/cuda.csv"; then
            echo "[$(date +%T)] repetition $rep/$total_reps: cuda (cached, skipping)"
        else
            run_csv_atomic "$dir/.done-cuda" "$dir/cuda.csv" \
                pin "${cores[6]}" "$cuda" "${cuda_args[@]}"
        fi
    fi
    echo "rep $rep phase 1: $(( $(stamp) - start )) s" >> "$out_dir/meta.txt"
    (( rep <= reps )) || continue
    for set in "${simd_sets[@]}"; do
        threads="${set%%:*}"
        timing=()
        (( threads > 1 )) && timing=(--sample-ms "$threaded_sample_ms")
        if is_done_csv "$dir/.done-simd-${threads}t" "$dir/simd-${threads}t.csv"; then
            echo "[$(date +%T)] repetition $rep/$reps: SIMD, $threads thread(s) (cached, skipping)"
        else
            echo "[$(date +%T)] repetition $rep/$reps: SIMD, $threads thread(s)"
            start=$(stamp)
            run_csv_atomic "$dir/.done-simd-${threads}t" "$dir/simd-${threads}t.csv" \
                pin "${set#*:}" "$host" "${simd_args[@]}" "${timing[@]}" --threads "$threads"
            echo "rep $rep simd ${threads}t: $(( $(stamp) - start )) s" >> "$out_dir/meta.txt"
        fi
        if (( threads > 1 )) && [[ -n "$loop_robots" ]]; then
            if is_done_csv "$dir/.done-loops-${threads}t" "$dir/loops-${threads}t.csv"; then
                echo "[$(date +%T)] repetition $rep/$reps: loops, $threads thread(s) (cached, skipping)"
            else
                start=$(stamp)
                run_csv_atomic "$dir/.done-loops-${threads}t" "$dir/loops-${threads}t.csv" \
                    pin "${set#*:}" "$host" "${loop_args[@]}" "${timing[@]}" --threads "$threads"
                echo "rep $rep loops ${threads}t: $(( $(stamp) - start )) s" >> "$out_dir/meta.txt"
            fi
        fi
    done
    if [[ -n "$python" ]]; then
        if is_done_csv "$dir/.done-overhead" "$dir/overhead.csv"; then
            echo "[$(date +%T)] repetition $rep/$reps: Python overhead (cached, skipping)"
        else
            echo "[$(date +%T)] repetition $rep/$reps: Python overhead"
            start=$(stamp)
            overhead_args=()
            (( overhead_extra_only )) && overhead_args=(--extra-only)
            tmp_ov="$dir/overhead.csv.tmp.$$"
            if PYTHONPATH="${python_path:-$build_dir/python}${PYTHONPATH:+:$PYTHONPATH}" \
                pin "${cores[0]}" "$python" -W ignore "$(dirname "$0")/python_overhead.py" \
                "${overhead_args[@]}" --csv "$tmp_ov" > "$dir/overhead.log" 2>&1; then
                mv -f "$tmp_ov" "$dir/overhead.csv"
                mark_done "$dir/.done-overhead"
            else
                rm -f "$tmp_ov"
                echo "rep $rep overhead: FAILED (see $dir/overhead.log)" | tee -a "$out_dir/meta.txt"
            fi
            echo "rep $rep overhead: $(( $(stamp) - start )) s" >> "$out_dir/meta.txt"
        fi
    fi
done
if (( run_parameters )); then
    if (( resume )) && [[ -f "$out_dir/.done-parameters" ]]; then
        echo "[$(date +%T)] per-robot parameters overhead (cached, skipping)"
    else
        echo "[$(date +%T)] per-robot parameters overhead"
        start=$(stamp)
        param_threads=8
        param_cpus="0-7"
        for set in "${simd_sets[@]}"; do
            if [[ "${set%%:*}" == "8" ]]; then
                param_cpus="${set#*:}"
            fi
        done
        param_jax_args=()
        if [[ -n "$python" ]]; then
            param_jax_args=(--python "$python" --python-path "${python_path:-$build_dir/python}")
        fi
        if python3 "$(dirname "$0")/parameter_overhead.py" --build "$build_dir" \
            --output-dir "$out_dir/parameters" --host-threads "$param_threads" \
            --host-cpus "$param_cpus" --cuda-cpu "${cores[6]}" \
            "${param_jax_args[@]}" \
            > "$out_dir/parameters.log" 2>&1; then
            mark_done "$out_dir/.done-parameters"
        else
            echo "parameters overhead: FAILED (see $out_dir/parameters.log)" | tee -a "$out_dir/meta.txt"
        fi
        echo "parameters overhead: $(( $(stamp) - start )) s" >> "$out_dir/meta.txt"
    fi
fi
echo "[$(date +%T)] done: $out_dir"
