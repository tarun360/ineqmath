#!/bin/bash

# ==============================================
# Evaluate Qwen3-14B (remote HF model via vLLM) on dev set
# Works both locally and inside Docker (/workspace mount)
# ==============================================

# Model config (downloaded by vLLM at runtime)
BASE_MODEL_ID="unsloth/Qwen3-14B-unsloth-bnb-4bit"
ENGINE_NAME="vllm-${BASE_MODEL_ID}"
MODEL_NAME="Qwen3-14B-local"
TOKENS=40000
MAX_RETRIES=3

# ==============================================
# Validation and Setup
# ==============================================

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

echo "=========================================="
echo "Starting Qwen3-14B Remote Model Evaluation"
echo "=========================================="

echo "✓ Using base model: $BASE_MODEL_ID"

echo "Detecting dev dataset..."

if [ "$DOCKER_RUN" -eq 1 ]; then
  # Inside Docker: assume current working directory is repo root (/workspace)
  DEV_DATA_PATH="data/json/dev.json"
  OUTPUT_PATH="/workspace/scratch/results/models_results_dev_data/"
  PY_SOLVE="models/scripts/solve.py"
  PY_GEN="models/scripts/generate_results.py"
else
  # Outside Docker: assume running from within models/scripts
  DEV_DATA_PATH="../../data/json/dev.json"
  OUTPUT_PATH="../../results/models_results_dev_data/"
  PY_SOLVE="solve.py"
  PY_GEN="generate_results.py"
fi

if [ ! -f "$DEV_DATA_PATH" ]; then
  echo "ERROR: Dev dataset not found at $DEV_DATA_PATH"
  exit 1
fi

echo "✓ Found dev dataset at: $DEV_DATA_PATH"

# Ensure output base exists (python will create subdirs)
mkdir -p "$OUTPUT_PATH" || true

# ==============================================
# Model Evaluation
# ==============================================

echo "Running evaluation for model: $MODEL_NAME"
echo "Using engine name: $ENGINE_NAME"
echo "Max tokens: $TOKENS"
echo "Max retries: $MAX_RETRIES"
echo "Dataset: Dev set (100 problems)"

LABEL=${MODEL_NAME}_dev_tokens_${TOKENS}

echo "----------------------------------------"
echo "Step 1: Running solve.py..."
echo "----------------------------------------"

python "$PY_SOLVE" \
    --test_data_path $DEV_DATA_PATH \
    --output_path $OUTPUT_PATH \
    --llm_engine_name "$ENGINE_NAME" \
    --run_label $LABEL \
    --use_cache \
    --max_workers 3 \
    --max_tokens $TOKENS \
    --test_num -1 \
    --max_retries $MAX_RETRIES \
    --resume

# Check if solve.py completed successfully
if [ $? -ne 0 ]; then
    echo "ERROR: solve.py failed. Please check the error messages above."
    exit 1
fi

echo "----------------------------------------"
echo "Step 2: Running generate_results.py..."
echo "----------------------------------------"

python "$PY_GEN" \
    --result_dir $OUTPUT_PATH \
    --run_label $LABEL \
    --use_cache \
    --max_workers 16

# Check if generate_results.py completed successfully
if [ $? -ne 0 ]; then
    echo "ERROR: generate_results.py failed. Please check the error messages above."
    exit 1
fi

echo "=========================================="
echo "✓ Evaluation completed successfully!"
echo "Results saved to: ${OUTPUT_PATH}${LABEL}/"
echo "Combined results: ${OUTPUT_PATH}${LABEL}/results.json"
echo "=========================================="

# Display summary information
echo ""
echo "Summary:"
echo "  Model: $MODEL_NAME (remote: $BASE_MODEL_ID)"
echo "  Dataset: Dev set (100 problems)"
echo "  Max tokens: $TOKENS"
echo "  Results directory: ${OUTPUT_PATH}${LABEL}/"
echo ""
echo "Next steps:"
echo "  1. Check the results.json file for evaluation metrics"
echo "  2. Review individual problem results in the 'raw' subdirectory"
echo "  3. Compare with other models on the leaderboard" 