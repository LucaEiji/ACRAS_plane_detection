#!/bin/bash
#SBATCH --job-name=acras-vlf-test
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --array=0-8
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load gcc python py-virtualenv
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
RUNS=(
    vlf-5339085-0 vlf-5339085-1 vlf-5339085-2
    vlf-5339085-3 vlf-5339085-4 vlf-5339085-5
    angle-variants-5331337-8 angle-variants-5331337-4 angle-variants-5331337-3
)
RUN="${RUNS[$SLURM_ARRAY_TASK_ID]}"
srun .venv/bin/python scripts/evaluate.py device=cuda \
    "checkpoint=outputs/training/$RUN/best.pt" \
    'test_dates=[2026-01-18,2026-09-21]' threshold_source=validation_f1 \
    "output_dir=outputs/evaluation/vlf-test-${SLURM_ARRAY_JOB_ID}/$RUN"
