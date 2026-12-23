# Shared paths for scripts/01_prepare_data.sh and scripts/02_train.sh.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TRAINER_DIR="$PROJECT_ROOT/trainer"
MODEL_TAG="${MODEL_TAG:-4b}"
TAG="${MODEL_TAG#qwen3-}"
MODEL_NAME="${MODEL_NAME:-qwen3-$TAG}"
MODEL_PATH="${MODEL_PATH:-$PROJECT_ROOT/models/Qwen3-${TAG%b}B}"

for component in "$MODEL_NAME" "${RUN_DATE:-unknown}" "${RUN_CONFIG:-default}"; do
    case "$component" in
        .|..|*/*) echo "Expected a single output directory name: $component" >&2; exit 1 ;;
    esac
done
OUT_DIR="$PROJECT_ROOT/output/$MODEL_NAME"
IASD_DATA="$OUT_DIR/iasd_data.json"
TRAIN_OUT_DIR="$OUT_DIR/${RUN_DATE:-unknown}"
# iasd_train.py appends the run name to its output directory.
EXP_DIR="$TRAIN_OUT_DIR/${RUN_CONFIG:-default}"

PY="${PYTHON:-python3}"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"
export PYTHONUNBUFFERED=1
