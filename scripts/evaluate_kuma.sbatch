#!/bin/bash
#SBATCH --job-name=acras-evaluate
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load gcc python py-virtualenv
if [ ! -x .venv/bin/python ]; then
    echo "Missing .venv/bin/python; install the project on Kuma first." >&2
    exit 1
fi

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1

srun .venv/bin/python -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"'
srun .venv/bin/python scripts/evaluate.py \
    device=cuda "output_dir=outputs/evaluation/kuma-${SLURM_JOB_ID}" "$@"
