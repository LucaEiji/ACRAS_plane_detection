#!/bin/bash
#SBATCH --job-name=acras-sweep
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --array=0-14
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load gcc python py-virtualenv

if [ ! -x .venv/bin/python ]; then
    echo "Missing .venv/bin/python; install the project on Kuma first." >&2
    exit 1
fi

# Model configurations are stored in configs/model/.
models=(airplane_cnn cnn_gru cnn)
learning_rates=(0.0001 0.0003 0.001 0.003 0.01)
task=$SLURM_ARRAY_TASK_ID
model_index=$((task / ${#learning_rates[@]}))
rate_index=$((task % ${#learning_rates[@]}))

if (( model_index >= ${#models[@]} )); then
    echo "Invalid array task: $task" >&2
    exit 1
fi
model=${models[$model_index]}
learning_rate=${learning_rates[$rate_index]}

if [ ! -f "configs/model/${model}.yaml" ]; then
    echo "Missing configs/model/${model}.yaml; add it before running $model." >&2
    exit 1
fi

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1

echo "Model: $model | Learning rate: $learning_rate | Task: $task"
srun .venv/bin/python -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"'
srun .venv/bin/python scripts/train.py \
    experiments=splits \
    "$@" \
    "model=$model" \
    "training.learning_rate=$learning_rate" \
    training.device=cuda \
    training.evaluate_test=false \
    "output_dir=outputs/training/sweep-${SLURM_ARRAY_JOB_ID}-${task}"
