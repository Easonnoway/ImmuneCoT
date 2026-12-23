#!/usr/bin/env bash
# This stage sends requests to the configured external provider.
set -euo pipefail
MODEL_TAG="${MODEL_TAG:-4b}"
source "$(dirname "$0")/internal/lib.sh"
export TARGET_MODEL="$MODEL_PATH"
export MODEL_TAG="$MODEL_NAME"
mkdir -p "$OUT_DIR"
"$PY" -u "$PROJECT_ROOT/pipeline/run_full_pipeline.py" 2>&1 | tee "$OUT_DIR/gen.log"
