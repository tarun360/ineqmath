#!/bin/bash
#SBATCH --job-name=qwen-lora-grpo-eval  ## Job name
#SBATCH --ntasks=1                       ## Run on a single CPU
#SBATCH --time=24:00:00                  ## Time limit hrs:min:sec (24 hours)
#SBATCH --output=docker_jobs/%j-out       ## Standard output (%j = job ID)
#SBATCH --error=docker_jobs/%j-err        ## Error log (%j = job ID)
#SBATCH --gres=gpu:1                     ## Number of GPUs needed
#SBATCH --partition=q_1day-1G            ## Queue partition
#SBATCH --mem=100GB                       ## Memory allocation

# Enable strict error handling
set -euo pipefail  # Exit on error, undefined vars, pipe failures
set -x             # Print commands as they execute (for debugging)

# Print job info
pwd; hostname; date | tee result

# Configuration - Edit these variables as needed
DOCKER_IMAGE="tarungupta360/proof-understanding"
SCRIPT_NAME="models/scripts/run_dev_data_vllm_qwen3_14b_lora_grpo.sh"
PROJECT_DIR=$(pwd)
CODE_DIR="/raid/cdstarung/ineqmath/$SLURM_JOB_ID/code"
SCRATCH_DIR="/raid/cdstarung/ineqmath/$SLURM_JOB_ID/scratch"
LORA_ADAPTER_SOURCE="/home/proj/24/cdstarung/backup/5893/scratch/grpo_proof_trees_20250728_173849/checkpoint-1500"

echo "Prerequisites verified successfully"

# Create directories and copy code
echo "Setting up directories for job $SLURM_JOB_ID and copying code..."
mkdir -p $CODE_DIR
mkdir -p $SCRATCH_DIR

# Remove existing code and copy fresh code
rm -rf $CODE_DIR/*
cp -r $PROJECT_DIR/* $CODE_DIR/

# Copy LoRA adapter to RAID directory
echo "Copying LoRA adapter to RAID directory..."
LORA_ADAPTER_DEST="$SCRATCH_DIR/lora_model_grpo"
mkdir -p $LORA_ADAPTER_DEST

if [ ! -d "$LORA_ADAPTER_SOURCE" ]; then
    echo "ERROR: LoRA adapter source not found at $LORA_ADAPTER_SOURCE"
    exit 1
fi

cp -r $LORA_ADAPTER_SOURCE/* $LORA_ADAPTER_DEST/

# Copy existing results to scratch directory for resume functionality
echo "Copying existing results to scratch directory for resume functionality..."
RESULTS_SOURCE="$PROJECT_DIR/results_grpo"
RESULTS_DEST="$SCRATCH_DIR/results_grpo"

if [ -d "$RESULTS_SOURCE" ]; then
    echo "Copying existing results from $RESULTS_SOURCE to $RESULTS_DEST"
    mkdir -p $RESULTS_DEST
    cp -r $RESULTS_SOURCE/* $RESULTS_DEST/
    echo "Existing results copied successfully"
else
    echo "No existing results found at $RESULTS_SOURCE - this will be a fresh run"
fi

echo "Code copied to $CODE_DIR"
echo "LoRA adapter copied to $LORA_ADAPTER_DEST"

# Run Docker container
docker run -t \
  --gpus '"device='$CUDA_VISIBLE_DEVICES'"' \
  -e WANDB_API_KEY=34b4065874fff60ab7d1088c1a388a8e4cbe7f9e \
  --name $SLURM_JOB_ID \
  --ipc=host \
  --shm-size=20GB \
  --user $(id -u $USER):$(id -g $USER) \
  -v $CODE_DIR:/workspace \
  -v $SCRATCH_DIR:/workspace/scratch \
  $DOCKER_IMAGE \
  bash -c "cd /workspace && chmod +x $SCRIPT_NAME && $SCRIPT_NAME --docker" | tee -a docker_jobs/$SLURM_JOB_ID-log

# Copy results back to repository
echo "Copying results back to repository..."
RESULTS_SOURCE="$SCRATCH_DIR/results_grpo"
RESULTS_DEST="$PROJECT_DIR/results_grpo"

if [ -d "$RESULTS_SOURCE" ]; then
    echo "Copying results from $RESULTS_SOURCE to $RESULTS_DEST"
    mkdir -p $RESULTS_DEST
    cp -r $RESULTS_SOURCE/* $RESULTS_DEST/
    echo "Results copied successfully"
else
    echo "WARNING: Results directory not found at $RESULTS_SOURCE"
fi

echo "Job completed at $(date)" 