#!/bin/bash

# ==============================================
# This script is for evaluating local Qwen3-14B model on dev set using vLLM.
# ==============================================

# Define the direct model path and configuration
LOCAL_MODEL_PATH="$HOME/.cache/huggingface/hub/models--unsloth--Qwen3-14B/snapshots/b8755c0b498d7b538068383748d6dc20397b4d1f"
ENGINE_NAME="vllm-${LOCAL_MODEL_PATH}"
MODEL_NAME="Qwen3-14B-local"
TOKENS=10000

# ==============================================
# Validation and Setup
# ==============================================

echo "=========================================="
echo "Starting Qwen3-14B Local Model Evaluation"
echo "=========================================="

# Check if the model directory exists and has config.json
if [ ! -d "$LOCAL_MODEL_PATH" ]; then
    echo "ERROR: Local model directory not found at: $LOCAL_MODEL_PATH"
    echo "Please ensure the model is downloaded and the path is correct."
    exit 1
fi

if [ ! -f "$LOCAL_MODEL_PATH/config.json" ]; then
    echo "ERROR: config.json not found in model directory: $LOCAL_MODEL_PATH"
    echo "Please ensure the model was downloaded correctly."
    exit 1
fi

echo "✓ Found model at: $LOCAL_MODEL_PATH"

# Check if dev dataset exists
DEV_DATA_PATH="../../data/json/dev.json"
if [ ! -f "$DEV_DATA_PATH" ]; then
    echo "ERROR: Dev dataset not found at: $DEV_DATA_PATH"
    echo "Please ensure you have downloaded the dataset:"
    echo "  cd ../../data"
    echo "  wget https://huggingface.co/datasets/AI4Math/IneqMath/resolve/main/json/all.tar.gz"
    echo "  tar -zxvf all.tar.gz"
    exit 1
fi

echo "✓ Found dev dataset at: $DEV_DATA_PATH"

# ==============================================
# Model Evaluation
# ==============================================

echo "Running evaluation for local model: $MODEL_NAME"
echo "Using model path: $LOCAL_MODEL_PATH"
echo "Using engine name: $ENGINE_NAME"
echo "Max tokens: $TOKENS"
echo "Dataset: Dev set (100 problems)"

LABEL=${MODEL_NAME}_dev_tokens_${TOKENS}

echo "----------------------------------------"
echo "Step 1: Running solve.py..."
echo "----------------------------------------"

python solve.py \
    --test_data_path $DEV_DATA_PATH \
    --output_path ../../results/models_results_dev_data/ \
    --llm_engine_name "$ENGINE_NAME" \
    --run_label $LABEL \
    --use_cache \
    --max_workers 3 \
    --max_tokens $TOKENS \
    --test_num -1

# Check if solve.py completed successfully
if [ $? -ne 0 ]; then
    echo "ERROR: solve.py failed. Please check the error messages above."
    exit 1
fi

echo "----------------------------------------"
echo "Step 2: Running generate_results.py..."
echo "----------------------------------------"

python generate_results.py \
    --result_dir ../../results/models_results_dev_data/ \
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
echo "Results saved to: ../../results/models_results_dev_data/$LABEL/"
echo "Combined results: ../../results/models_results_dev_data/$LABEL/results.json"
echo "=========================================="

# Display summary information
echo ""
echo "Summary:"
echo "  Model: $MODEL_NAME"
echo "  Model Path: $LOCAL_MODEL_PATH"
echo "  Dataset: Dev set (100 problems)"
echo "  Max tokens: $TOKENS"
echo "  Results directory: ../../results/models_results_dev_data/$LABEL/"
echo ""
echo "Next steps:"
echo "  1. Check the results.json file for evaluation metrics"
echo "  2. Review individual problem results in the 'raw' subdirectory"
echo "  3. Compare with other models on the leaderboard" 