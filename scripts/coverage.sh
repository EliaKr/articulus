#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"
build_dir="${repo_root}/build/dev-coverage"
profraw_dir="${build_dir}/profraw"
profdata_file="${build_dir}/articulus.profdata"

emit_html=false
if [[ "${1:-}" == "--html" ]]; then
    emit_html=true
fi

for tool in cmake ctest llvm-profdata llvm-cov; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "Required tool not found on PATH: ${tool}" >&2
        exit 1
    fi
done

rm -rf "${profraw_dir}" "${profdata_file}"
mkdir -p "${profraw_dir}"

cmake --preset dev-coverage -S "${repo_root}"
cmake --build --preset dev-coverage --target \
    articulus_core_tests articulus_simd_tests articulus_io_tests articulus_asset_tests

LLVM_PROFILE_FILE="${profraw_dir}/%p-%m.profraw" \
    ctest --preset dev-coverage --parallel "$(nproc)"

llvm-profdata merge -sparse "${profraw_dir}"/*.profraw -o "${profdata_file}"

bins=(
    "${build_dir}/articulus_core_tests"
    "${build_dir}/articulus_simd_tests"
    "${build_dir}/articulus_io_tests"
    "${build_dir}/articulus_asset_tests"
)
object_args=()
for bin in "${bins[@]}"; do
    if [[ -x "${bin}" ]]; then
        object_args+=(-object "${bin}")
    fi
done

ignore_regex='(^|.*/)(tests|third_party|build)/.*'
llvm-cov report "${object_args[@]}" \
    -instr-profile="${profdata_file}" \
    -ignore-filename-regex="${ignore_regex}" \
    "${repo_root}/include" "${repo_root}/src"

if [[ "${emit_html}" == true ]]; then
    html_dir="${build_dir}/html"
    llvm-cov show "${object_args[@]}" \
        -instr-profile="${profdata_file}" \
        -ignore-filename-regex="${ignore_regex}" \
        -format=html -output-dir="${html_dir}" \
        "${repo_root}/include" "${repo_root}/src"
    echo "HTML coverage report written to ${html_dir}/index.html"
fi
