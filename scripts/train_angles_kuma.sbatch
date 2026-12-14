#!/bin/bash
#SBATCH --job-name=acras-angles
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load gcc python py-virtualenv
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8

MODELS=(summary_cnn_gru summary_cnn_gru angular_cnn_gru angular_cnn_gru)
WEIGHTED=(false true false true)
TASK="$SLURM_ARRAY_TASK_ID"
srun .venv/bin/python -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"'
srun .venv/bin/python scripts/train.py \
    experiments=angular_comparison \
    "model=${MODELS[$TASK]}" "training.balance_classes=${WEIGHTED[$TASK]}" \
    training.device=cuda \
    "output_dir=outputs/training/angles-${SLURM_ARRAY_JOB_ID}-${TASK}" "$@"
