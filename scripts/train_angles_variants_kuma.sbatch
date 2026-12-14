#!/bin/bash
#SBATCH --job-name=acras-angle-variants
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --array=0-13
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load gcc python py-virtualenv
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# Each model has an unweighted task followed by a weighted task.
MODELS=(
    angular_cnn_gru
    angular_cnn_temporal
    angular_cnn_wide
    angular_cnn_max
    angular_cnn_temporal_max
    angular_cnn_deep
    summary_cnn_gru
)
WEIGHTED=(false true)
TASK="$SLURM_ARRAY_TASK_ID"
MODEL="${MODELS[$((TASK / 2))]}"
BALANCE="${WEIGHTED[$((TASK % 2))]}"
echo "Task $TASK: model=$MODEL weighted=$BALANCE seed=42"
srun .venv/bin/python -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"'
srun .venv/bin/python scripts/train.py \
    experiments=angular_comparison \
    "model=$MODEL" "training.balance_classes=$BALANCE" \
    training.device=cuda \
    "output_dir=outputs/training/angle-variants-${SLURM_ARRAY_JOB_ID}-${TASK}"
