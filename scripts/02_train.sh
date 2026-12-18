#!/usr/bin/env bash
# Train the student on existing prefixes. No external agents run in this stage.
set -euo pipefail
MODEL_TAG="${MODEL_TAG:-4b}"
RUN_DATE="${RUN_DATE:-$(date +%Y-%m-%d)}"
RUN_CONFIG="${RUN_CONFIG:-immunecot_${MODEL_TAG#qwen3-}_main}"
source "$(dirname "$0")/internal/lib.sh"

export IASD_DATA_PATH="${IASD_DATA_PATH:-$IASD_DATA}"
[[ -f "$IASD_DATA_PATH" ]] || { echo "Set IASD_DATA_PATH to a training JSON file or run stage 01." >&2; exit 1; }
[[ -d "$MODEL_PATH" ]] || { echo "Set MODEL_PATH to a local Qwen3 directory. Missing $MODEL_PATH" >&2; exit 1; }
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# vLLM 0.11 external_launcher shares the training process for parameter sync.
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

accelerate launch \
    --config_file "$TRAINER_DIR/config/accelerate_1gpu.yaml" \
    --num_processes "${NGPUS:-1}" \
    --gradient_accumulation_steps "${GRAD_ACCUM:-4}" \
    "$TRAINER_DIR/iasd_train.py" \
    --model_name_or_path "$MODEL_PATH" \
    --output_dir "$TRAIN_OUT_DIR" --run_config "$RUN_CONFIG" \
    --seed "${SEED:-42}" --data_seed "${SEED:-42}" \
    --num_train_epochs "${EPOCHS:-2}" --learning_rate "${LR:-5e-6}" \
    --optim adamw_torch_fused --lr_scheduler_type linear --warmup_ratio 0 --max_grad_norm 1 \
    --per_device_train_batch_size "${PER_DEVICE_BS:-4}" \
    --gradient_accumulation_steps "${GRAD_ACCUM:-4}" \
    --gradient_checkpointing --bf16 \
    --save_steps "${SAVE_STEPS:-20}" --save_total_limit "${SAVE_TOTAL_LIMIT:-1}" \
    --logging_steps 2 --report_to none \
    --max_completion_length "${MAX_COMPLETION:-2048}" --max_length "${MAX_LENGTH:-4608}" \
    --temperature 0.7 --top_p 0.95 --top_k 20 \
    --top_k_loss 256 --jsd_token_clip "${JSD_TOKEN_CLIP:-1.0}" --base_clamp -20 \
    --pure_lambda_detect "${LAMBDA_D:-0.5}" --pure_lambda_respond "${LAMBDA_R:-0.7}" \
    --fusion_mode "${FUSION_MODE:-poe}"
echo "Training complete: $EXP_DIR"
