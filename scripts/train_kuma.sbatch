#!/bin/bash
#SBATCH --job-name=acras-train
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

# Submit from the repository root. Slurm writes its log there as well.
cd "$SLURM_SUBMIT_DIR"
# Use the same SCITAS Python stack used to create the virtual environment.
module load gcc python py-virtualenv
if [ ! -x .venv/bin/python ]; then
    echo "Missing .venv/bin/python; install the project on Kuma first." >&2
    exit 1
fi

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1

# The caller supplies dataset_dir and disjoint date overrides.
# Select a model with model=<name>; Hydra defaults to airplane_cnn.
# CUDA must be visible on the allocated GPU node; fail before writing results.
srun .venv/bin/python -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"'
srun .venv/bin/python scripts/train.py \
    training.device=cuda "output_dir=outputs/training/kuma-${SLURM_JOB_ID}" "$@"
