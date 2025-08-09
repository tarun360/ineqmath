#!/bin/bash
#SBATCH --job-name=qwen-local-eval      ## Job name
#SBATCH --ntasks=1                      ## Run on a single CPU
#SBATCH --time=24:00:00                 ## Time limit hrs:min:sec (24 hours)
#SBATCH --output=docker_jobs/%j-out     ## Standard output (%j = job ID)
#SBATCH --error=docker_jobs/%j-err      ## Error log (%j = job ID)
#SBATCH --gres=gpu:1                    ## Number of GPUs needed
#SBATCH --partition=q_1day-1G           ## Queue partition
#SBATCH --mem=100GB                     ## Memory allocation

# Enable strict error handling
set -euo pipefail
set -x

# Print job info
pwd; hostname; date | tee result

# Configuration
DOCKER_IMAGE="tarungupta360/proof-understanding"
SCRIPT_NAME="models/scripts/run_dev_data_vllm_qwen3_14b_local.sh"
PROJECT_DIR=$(pwd)
CODE_DIR="/raid/cdstarung/ineqmath/$SLURM_JOB_ID/code"
SCRATCH_DIR="/raid/cdstarung/ineqmath/$SLURM_JOB_ID/scratch"

echo "Prerequisites verified successfully"

# Create directories and copy code
echo "Setting up directories for job $SLURM_JOB_ID and copying code..."
mkdir -p "$CODE_DIR" "$SCRATCH_DIR"

# Remove existing code and copy fresh code
rm -rf "$CODE_DIR"/*
cp -r "$PROJECT_DIR"/* "$CODE_DIR"/

echo "Code copied to $CODE_DIR"

# Copy existing results to scratch directory for resume functionality
echo "Syncing existing results to scratch (if any) for resume capability..."
RESULTS_SOURCE="$PROJECT_DIR/results"
RESULTS_DEST="$SCRATCH_DIR/results"
if [ -d "$RESULTS_SOURCE" ]; then
  mkdir -p "$RESULTS_DEST"
  cp -r "$RESULTS_SOURCE"/* "$RESULTS_DEST"/ || true
  echo "Existing results synced"
else
  echo "No existing results found at $RESULTS_SOURCE"
fi

# Run Docker container
docker run -t \
  --gpus '"device='$CUDA_VISIBLE_DEVICES'"' \
  -e WANDB_API_KEY=34b4065874fff60ab7d1088c1a388a8e4cbe7f9e \
  --name $SLURM_JOB_ID \
  --ipc=host \
  --shm-size=20GB \
  --user $(id -u $USER):$(id -g $USER) \
  -v "$CODE_DIR":/workspace \
  -v "$SCRATCH_DIR":/workspace/scratch \
  $DOCKER_IMAGE \
  bash -c "cd /workspace && chmod +x $SCRIPT_NAME && $SCRIPT_NAME --docker" | tee -a docker_jobs/$SLURM_JOB_ID-log

# Copy results back to repository
echo "Copying results back to repository..."
RESULTS_SOURCE="$SCRATCH_DIR/results"
RESULTS_DEST="$PROJECT_DIR/results"
if [ -d "$RESULTS_SOURCE" ]; then
  mkdir -p "$RESULTS_DEST"
  cp -r "$RESULTS_SOURCE"/* "$RESULTS_DEST"/
  echo "Results copied successfully"
else
  echo "WARNING: Results directory not found at $RESULTS_SOURCE"
fi

echo "Job completed at $(date)"