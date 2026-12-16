#!/bin/bash
#SBATCH --job-name=acras-replay
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load gcc python py-virtualenv
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# Pass checkpoint, evaluation days and raw/aircraft directories as Hydra overrides.
srun .venv/bin/python scripts/evaluate_replay.py \
    device=cuda "output_dir=outputs/replay_evaluation/kuma-${SLURM_JOB_ID}" "$@"
