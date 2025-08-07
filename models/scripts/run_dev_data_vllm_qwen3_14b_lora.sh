#!/bin/bash

# ==============================================
# Evaluate LoRA fine-tuned Qwen3-14B model on dev set
# Uses solve.py with LoRA support and custom port
# ==============================================

# Configuration
BASE_MODEL_ID="unsloth/Qwen3-14B-unsloth-bnb-4bit"
LORA_ADAPTER_PATH="/home/proj/24/cdstarung/backup/5920/scratch/proof_distillation_20250730_145312/lora_model"
ADAPTER_NAME="ineqmath_lora"
MODEL_NAME="Qwen3-14B-LoRA-ineqmath"
TOKENS=10000
PORT=8895  # Use different port to avoid conflicts

echo "=========================================="
echo "Starting Qwen3-14B LoRA Model Evaluation"
echo "=========================================="

# Validation
echo "✓ Using base model: $BASE_MODEL_ID"

if [ ! -d "$LORA_ADAPTER_PATH" ] || [ ! -f "$LORA_ADAPTER_PATH/adapter_model.safetensors" ]; then
    echo "ERROR: LoRA adapter not found at: $LORA_ADAPTER_PATH"
    exit 1
fi

if [ ! -f "../../data/json/dev.json" ]; then
    echo "ERROR: Dev dataset not found"
    exit 1
fi

echo "✓ All files validated"
echo "✓ Using port: $PORT"

# Run evaluation with LoRA support
LABEL="${MODEL_NAME}_dev_tokens_${TOKENS}"

echo "Running solve.py with LoRA support..."
python solve.py \
    --test_data_path ../../data/json/dev.json \
    --output_path ../../results/models_results_dev_data/ \
    --llm_engine_name "vllm-$BASE_MODEL_ID" \
    --run_label "$LABEL" \
    --use_cache \
    --max_workers 2 \
    --max_tokens $TOKENS \
    --test_num -1 \
    --vllm_port $PORT \
    --enable_lora \
    --lora_modules "${ADAPTER_NAME}=${LORA_ADAPTER_PATH}" \
    --max_lora_rank 32

if [ $? -ne 0 ]; then
    echo "ERROR: Evaluation failed"
    exit 1
fi

# Generate results
echo "Generating results..."
python generate_results.py \
    --result_dir ../../results/models_results_dev_data/ \
    --run_label "$LABEL" \
    --use_cache \
    --max_workers 16

echo "=========================================="
echo "✓ Evaluation completed successfully!"
echo "Results: ../../results/models_results_dev_data/$LABEL/results.json"
echo "Port used: $PORT"
echo "==========================================" 