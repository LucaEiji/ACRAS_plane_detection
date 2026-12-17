#!/bin/bash
#SBATCH --job-name=acras-vlf
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --array=0-5
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load gcc python py-virtualenv
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=42
export CUBLAS_WORKSPACE_CONFIG=:4096:8

METHODS=(vlf_per_second vlf_separate_temporal)
TASK="$SLURM_ARRAY_TASK_ID"
METHOD="${METHODS[$((TASK / 3))]}"
case $((TASK % 3)) in
    0)  # D, unweighted: longer temporal kernels and average/max pooling.
        OPTIONS=(model.angular_time_kernel=5 model.angular_pooling=average_max
                 training.balance_classes=false)
        ;;
    1)  # B, unweighted: wider angular kernels.
        OPTIONS=(model.azimuth_kernel=7 model.elevation_kernel=5
                 training.balance_classes=false)
        ;;
    2)  # A, weighted: longer temporal kernels and average pooling.
        OPTIONS=(model.angular_time_kernel=5 training.balance_classes=true)
        ;;
esac

echo "Task $TASK: method=$METHOD seed=42 ${OPTIONS[*]}"
srun .venv/bin/python -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"'
srun .venv/bin/python scripts/train.py \
    "experiments=$METHOD" "${OPTIONS[@]}" training.device=cuda \
    "output_dir=outputs/training/vlf-${SLURM_ARRAY_JOB_ID}-${TASK}"
