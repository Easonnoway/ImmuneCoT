#!/usr/bin/env bash
# Legacy entry point for the component ablations, now RQ4 in the paper.
set -euo pipefail
: "${IASD_DATA_PATH:?Set IASD_DATA_PATH to a training JSON file}"
export MODEL_TAG="${MODEL_TAG:-4b}"
export RUN_DATE="${RUN_DATE:-$(date +%Y-%m-%d)}"

run_variant() {
    RUN_CONFIG="rq3_$1" LAMBDA_D="$2" LAMBDA_R="$3" FUSION_MODE=poe \
        bash "$(dirname "$0")/02_train.sh"
}

run_variant recognition_only 0.5 0.0
run_variant response_only    0.0 0.7
run_variant immunecot        0.5 0.7
