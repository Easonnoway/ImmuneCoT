#!/usr/bin/env bash
# Usage: bash scripts/run_all.sh [1.7b|4b|8b] [01|02 ...]
# With an external training file, skip construction unless explicitly requested.
set -euo pipefail
SCRIPTS_DIR="$(cd "$(dirname "$0")" && pwd)"

case "${1:-}" in
    -h|--help)
        echo "Usage: bash scripts/run_all.sh [1.7b|4b|8b] [01|02 ...]"
        echo "01 constructs data using an external API. 02 trains locally. With IASD_DATA_PATH the default is 02, otherwise 01 02."
        exit 0 ;;
    1.7b|4b|8b|qwen3-*) MODEL_TAG="$1"; shift ;;
esac
export MODEL_TAG="${MODEL_TAG:-4b}"
case "${MODEL_TAG#qwen3-}" in
    1.7b|4b|8b) ;;
    *) echo "Unsupported model tag: $MODEL_TAG" >&2; exit 1 ;;
esac

if [ "$#" -eq 0 ]; then
    if [[ -n ${IASD_DATA_PATH:-} ]]; then set -- 02; else set -- 01 02; fi
fi
# Validate the entire request before starting any paid construction calls.
steps=()
for stage in "$@"; do
    case "$stage" in
        01) steps+=("01_prepare_data.sh") ;;
        02) steps+=("02_train.sh") ;;
        *) echo "Unknown stage: $stage (expected 01 or 02)" >&2; exit 1 ;;
    esac
done

if [[ -n ${IASD_DATA_PATH:-} && " $* " == *" 01 "* && " $* " == *" 02 "* ]]; then
    echo "Unset IASD_DATA_PATH to construct and train on the same data, or select stage 02." >&2
    exit 1
fi

echo "ImmuneCoT | model $MODEL_TAG | stages $*"
for script in "${steps[@]}"; do
    bash "$SCRIPTS_DIR/$script"
done
