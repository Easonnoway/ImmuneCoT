#!/usr/bin/env bash
# Run once per model with a separate output directory to compare runs.
set -euo pipefail

usage() {
    echo "Usage: bash benchmarks/eval_xstest.sh MODEL_PATH OUTPUT_DIR [generation options]"
    echo "Input: xstest.json under benchmarks/ or RQ1_RQ3/ in \$IMMUNECOT_DATA_DIR"
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    usage
    exit 0
fi
if [[ -z ${1:-} || -z ${2:-} ]]; then
    usage >&2
    exit 2
fi

here="$(cd "$(dirname "$0")" && pwd)"
python_bin="${PYTHON:-python3}"
model="$1"
out="$2"
shift 2

"$python_bin" "$here/gen_harmbench.py" "$model" "$out/generations.json" --benchmark xstest "$@"
"$python_bin" "$here/judge_xstest.py" "$out/generations.json" "$out/judged.json"
echo "Summary saved to $out/judged_summary.json"
