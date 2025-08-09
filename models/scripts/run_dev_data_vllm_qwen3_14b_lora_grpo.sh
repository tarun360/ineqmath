#!/bin/bash

# ==============================================
# Evaluate LoRA fine-tuned Qwen3-14B model on dev set (GRPO version)
# Uses solve.py with LoRA support and custom port
# ==============================================

# Configuration
BASE_MODEL_ID="unsloth/Qwen3-14B-unsloth-bnb-4bit"

# Parse flags
DOCKER_RUN=0
for arg in "$@"; do
  case $arg in
    --docker|-d)
      DOCKER_RUN=1
      shift
      ;;
    *)
      ;;
  esac
done
# Use RAID-mounted path when running in Docker, fallback to home path for local testing
if [ -d "/workspace/scratch/lora_model_grpo" ]; then
    LORA_ADAPTER_PATH="/workspace/scratch/lora_model_grpo"
else
    LORA_ADAPTER_PATH="/home/proj/24/cdstarung/backup/5893/scratch/grpo_proof_trees_20250728_173849/grpo_model"
fi
ADAPTER_NAME="ineqmath_lora"
MODEL_NAME="Qwen3-14B-LoRA-GRPO-ineqmath"
TOKENS=40000
PORT=8896  # Use different port to avoid conflicts
MAX_RETRIES=3  # Number of retries for failed problems

echo "=========================================="
echo "Starting Qwen3-14B LoRA Model Evaluation (GRPO)"
echo "=========================================="

# Validation
echo "✓ Using base model: $BASE_MODEL_ID"

if [ ! -d "$LORA_ADAPTER_PATH" ] || [ ! -f "$LORA_ADAPTER_PATH/adapter_model.safetensors" ]; then
    echo "ERROR: LoRA adapter not found at: $LORA_ADAPTER_PATH"
    exit 1
fi

# Set paths based on environment
if [ "$DOCKER_RUN" -eq 1 ]; then
    DEV_DATA_PATH="data/json/dev.json"
    OUTPUT_PATH="/workspace/scratch/results_grpo/models_results_dev_data/"
    PY_SOLVE="models/scripts/solve.py"
    PY_GEN="models/scripts/generate_results.py"
else
    # Assume running from within models/scripts
    DEV_DATA_PATH="../../data/json/dev.json"
    OUTPUT_PATH="../../results_grpo/models_results_dev_data/"
    PY_SOLVE="solve.py"
    PY_GEN="generate_results.py"
fi

if [ ! -f "$DEV_DATA_PATH" ]; then
    echo "ERROR: Dev dataset not found at $DEV_DATA_PATH"
    exit 1
fi

echo "✓ All files validated"
echo "✓ Using port: $PORT"
echo "✓ Max retries: $MAX_RETRIES"

# Run evaluation with LoRA support
LABEL="${MODEL_NAME}_dev_tokens_${TOKENS}"

mkdir -p "$OUTPUT_PATH" || true

echo "Running solve.py with LoRA support and retry mechanism..."
python "$PY_SOLVE" \
    --test_data_path $DEV_DATA_PATH \
    --output_path $OUTPUT_PATH \
    --llm_engine_name "vllm-$BASE_MODEL_ID" \
    --run_label "$LABEL" \
    --use_cache \
    --max_workers 2 \
    --max_tokens $TOKENS \
    --test_num -1 \
    --vllm_port $PORT \
    --enable_lora \
    --lora_modules "${ADAPTER_NAME}=${LORA_ADAPTER_PATH}" \
    --max_lora_rank 32 \
    --max_retries $MAX_RETRIES \
    --resume

if [ $? -ne 0 ]; then
    echo "ERROR: Evaluation failed"
    exit 1
fi

# Generate results
echo "Generating results..."
python "$PY_GEN" \
    --result_dir $OUTPUT_PATH \
    --run_label "$LABEL" \
    --use_cache \
    --max_workers 16

echo "=========================================="
echo "✓ Evaluation completed successfully!"
echo "Results: $OUTPUT_PATH$LABEL/results.json"
echo "Port used: $PORT"
echo "Max retries: $MAX_RETRIES"
echo "==========================================" 