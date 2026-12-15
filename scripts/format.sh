#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"
config_file="${repo_root}/.clang-format"
clang_format="${CLANG_FORMAT:-clang-format}"

if [[ ! -f "${config_file}" ]]; then
    echo "Formatting configuration not found: ${config_file}" >&2
    exit 1
fi

if ! command -v "${clang_format}" >/dev/null 2>&1; then
    echo "clang-format was not found: ${clang_format}" >&2
    exit 1
fi

check_only=false
if [[ "${1:-}" == "--check" ]]; then
    check_only=true
    shift
fi

source_extensions=(
    '*.c'
    '*.cc'
    '*.cpp'
    '*.cxx'
    '*.cu'
    '*.h'
    '*.hh'
    '*.hpp'
    '*.hxx'
    '*.cuh'
)

files=()
if (($# > 0)); then
    for path in "$@"; do
        if [[ -f "${path}" ]]; then
            case "${path}" in
                *.c|*.cc|*.cpp|*.cxx|*.cu|*.h|*.hh|*.hpp|*.hxx|*.cuh) ;;
                *)
                    echo "Unsupported formatting file type: ${path}" >&2
                    exit 1
                    ;;
            esac
            files+=("${path}")
        else
            echo "Only existing C/C++/CUDA source files may be passed: ${path}" >&2
            exit 1
        fi
    done
else
    while IFS= read -r -d '' file; do
        if [[ -f "${repo_root}/${file}" ]]; then
            files+=("${repo_root}/${file}")
        fi
    done < <(
        git -C "${repo_root}" ls-files --cached --others --exclude-standard -z -- \
            "${source_extensions[@]}" ':!third_party'
    )
fi

if ((${#files[@]} == 0)); then
    echo "No C/C++/CUDA source files found."
    exit 0
fi

clang_format_args=("--style=file:${config_file}")
if [[ "${check_only}" == true ]]; then
    clang_format_args+=(--dry-run --Werror)
else
    clang_format_args+=(-i)
fi

separator="${script_dir}/format/separate_function_blocks.py"
separator_args=()
if [[ "${check_only}" == true ]]; then
    separator_args+=(--check)
fi
python3 "${separator}" "${separator_args[@]}" "${files[@]}"

"${clang_format}" "${clang_format_args[@]}" "${files[@]}"

if [[ "${check_only}" == true ]]; then
    echo "Formatting check passed for ${#files[@]} source files."
else
    echo "Formatted ${#files[@]} source files."
fi
