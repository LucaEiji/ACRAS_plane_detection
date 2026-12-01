# CNN models

The CNN models classify ACRAS low-frequency (LF) acoustic spectrogram windows
as aircraft-proximity positive or negative. The label is based on nearby aircraft
observations, not confirmed acoustic audibility. With the default dataset settings,
a positive label means a selected aircraft was within 5 km during the final six
seconds of the window. See [dataset creation](../../scripts/README.md#create-the-window-dataset)
for the labeling settings.

## Architecture

The spectrograms in these runs have shape `(batch, 1, 30, 801)`. Each CNN v1
block uses a 3 × 3 convolution, ReLU, and 2 × 2 max pooling. The three blocks
have 16, 32, and 64 channels. CNN v2 uses two blocks with 32 and 64 channels
and adds batch normalization before each ReLU. Both models use adaptive average
pooling to 1 × 1, dropout, and a linear layer that returns one logit.
`BCEWithLogitsLoss` combines sigmoid and binary cross-entropy for training;
Adam updates the model parameters.

## Dataset

Training reads daily processed Parquet files with 30-second windows. Each file
must contain `lf_spectrogram`, binary `label`, and timezone-aware `window_start`
and `window_end` columns. Spectrograms must be finite, two-dimensional, and
the same shape across splits. Windows must stay within one local calendar day.

Normalization uses a scalar mean and standard deviation calculated from training
spectrograms only. In `single_day` mode, the last fraction of windows by start
time is used for exploratory validation; training windows crossing the split
boundary are discarded. In `multi_day` mode, training, validation, and optional
test files must have disjoint local calendar days.

## Training

Install the environment with `uv sync` and prepare the daily window dataset as
described in [scripts/README.md](../../scripts/README.md#create-the-window-dataset).
Run commands from the repository root. Select `experiment=multi_day` to use 12
training days (the 16th of each month from November 2025 through October 2026,
with **2026-05-23** replacing **2026-05-16**) and two validation days
(**2026-03-23** and **2026-09-21**): 67,565 training and 11,489 validation windows.
The experiment uses the existing aircraft-proximity proxy labels and accepts the
documented FLIGHTS completeness limitation. Metrics measure agreement with those
proxy labels, not verified ground truth.

Both runs use training-only normalization, seed 42, batch size 32, Adam with
learning rate 0.001 and no weight decay, BCE with logits, and dropout 0.3.
Training stops after three consecutive epochs without a strict decrease in
validation loss (`early_stopping_patience=3`, `early_stopping_min_delta=0.0`)
or at the 50-epoch cap. `best.pt` stores the first checkpoint with the lowest
validation loss, plus the resolved configuration and normalization statistics.
`metrics.json` records the best epoch, epochs run, stopping status, and history.

Run the matched experiment and compare the saved best checkpoints:

```powershell
uv run --locked python scripts/train_cnn.py experiment=multi_day model=v1
uv run --locked python scripts/train_cnn.py experiment=multi_day model=v2
uv run --locked python scripts/compare_cnn.py --root outputs/cnn_comparison_multi_day
```

Checkpoints and metrics go to `outputs/cnn_comparison_multi_day/v1/` and
`outputs/cnn_comparison_multi_day/v2/`. The comparison checks matching run
settings and normalization, accepts different valid stopping epochs, and reports
best and actual epochs in `results.csv`. To preview the resolved split without
training, append `--cfg job --resolve` to either training command.

For a custom multi-day run, override `train_files`, `validation_files`, and
optionally `test_files`. Paths can be relative to the repository root or absolute.
Training checks split disjointness using actual Europe/Zurich window dates. An
optional test split is evaluated with the best checkpoint; the default experiment
has no test split. `channels` applies only to v1.

For an exploratory single-day run, supply only the training file. The legacy
profile retains 20 epochs, no early stopping, and a chronological validation
fraction of 0.2. Set a fresh output directory to keep any earlier results:

```powershell
uv run --locked python scripts/train_cnn.py mode=single_day 'train_files=[data/processed/window_datasets/30s_stride30s_J_5000m_label6s_complete/2026-09-16.parquet]' output_dir=outputs/cnn_exploratory
```

## SCITAS GPU runbook

Use one cluster for both models. Confirm the login hostname, Slurm account and
GPU partition against the course instructions. `/work/cs-433` is the fileset
path, not necessarily the Slurm account name. Both jobs request one GPU and
pass `device=cuda`, which fails before loading data if CUDA is unavailable.

### 1. Transfer the project and 14 Parquets

Run from the **local repository root in Bash with `rsync`** (e.g. WSL on Windows).
Set your SCITAS login name and select the course-confirmed login hostname for
Jed or Kuma. Transfer only the listed source files and experiment inputs:

```bash
SCITAS_USER=YOUR_LOGIN
SCITAS_HOST=jed.hpc.epfl.ch  # Or kuma.hpc.epfl.ch; confirm with the course.
REMOTE="$SCITAS_USER@$SCITAS_HOST"
BASE="/work/cs-433/$SCITAS_USER/acras"
DATASET="data/processed/window_datasets/30s_stride30s_J_5000m_label6s_complete"
ssh "$REMOTE" "umask 077; mkdir -p '$BASE/project' '$BASE/parquets' '$BASE/runs'"
rsync -rtR README.md pyproject.toml uv.lock docs/models/README.md configs/cnn.yaml \
  scripts/{train_cnn,evaluate_cnn,compare_cnn}.py src/acras/{__init__,paths}.py \
  src/acras/models/cnn.py "$REMOTE:$BASE/project/"
rsync -rt --ignore-existing --partial-dir=.rsync-partial \
  "$DATASET"/{2025-11-16,2025-12-16,2026-01-16,2026-02-16,2026-03-16,2026-04-16,2026-05-23,2026-06-16,2026-07-16,2026-08-16,2026-09-16,2026-10-16,2026-03-23,2026-09-21}.parquet \
  "$REMOTE:$BASE/parquets/"
ssh "$REMOTE"
```

### 2. Install on the SCITAS login node

```bash
BASE="/work/cs-433/$USER/acras"
PROJECT="$BASE/project"
PARQUETS="$BASE/parquets"
cd "$PROJECT"
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/0.13.0/install.sh | sh
uv python install 3.12.15
uv sync --locked --no-dev --python 3.12.15
uv run --locked --no-sync --offline python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.version.cuda is not None'
sinfo -o '%P %G %l %a'
sacctmgr -nP show assoc where user="$USER" format=Cluster,Account,Partition
```

`uv.lock` selects PyTorch 2.15.0 with CUDA 13-series dependencies on supported
Linux systems. Use the locked environment rather than replacing Torch with an
unlocked wheel. A login node can lack a visible GPU even when the build has
CUDA. The smoke jobs check the compute node's actual driver and GPU; if the
driver cannot run the locked build, ask SCITAS for a compatible allocation.

### 3. Materialize and check the Slurm launcher

The shared launcher below supports `v1` and `v2`. `smoke` caps each Parquet at
8 windows, runs one training and validation epoch through the normal pipeline,
and writes separate smoke checkpoints. Materialize it on SCITAS from the
checked-in block. Use a new `RUN_ROOT` to retry a failed or completed run.

```bash
launcher="$PROJECT/scripts/train_cnn_scitas.sbatch"
awk '{sub(/\r$/, "")} /^<!-- scitas-sbatch-end -->/{exit} in_block && !/^```/{print} /^<!-- scitas-sbatch-begin -->/{in_block=1}' \
  docs/models/README.md > "$launcher"
test -s "$launcher" && bash -n "$launcher"
```

<!-- scitas-sbatch-begin -->
```bash
#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
    echo "Usage: $0 {v1|v2} {smoke|full} DATASET_DIR RUN_ROOT" >&2
    exit 2
fi
model=$1
mode=$2
dataset_dir=$3
run_root=$4
case "$model" in
    v1|v2) ;;
    *) echo "Unknown model: $model" >&2; exit 2 ;;
esac
case "$mode" in
    smoke) extra=(smoke_test=true epochs=1); run_root="$run_root/smoke" ;;
    full) extra=() ;;
    *) echo "Unknown run mode: $mode" >&2; exit 2 ;;
esac
if [[ "$dataset_dir" != /* || "$run_root" != /* || ! -d "$dataset_dir" ]]; then
    echo 'Use absolute paths and an existing dataset directory.' >&2
    exit 2
fi
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
test -f scripts/train_cnn.py
command -v uv >/dev/null
nvidia-smi
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg
mkdir -p -- "$run_root"
output_dir="$run_root/$model"
mkdir -- "$output_dir"  # Fail if a previous run already owns this directory.
exec uv run --locked --no-sync --offline python -u scripts/train_cnn.py \
    experiment=multi_day "model=$model" device=cuda "dataset_dir=$dataset_dir" \
    "output_dir=$output_dir" "${extra[@]}"
```
<!-- scitas-sbatch-end -->

### 4. Submit the smoke jobs, then the full jobs

Run from `$PROJECT` in the same Bash session. Use course-approved partition,
account, and limits. The values below are starting points; `--mem` is **host
RAM**, and both full runs load spectra into host memory. Set `GPU_REQUEST`
to the cluster's GPU resource syntax; use the same GPU type for both models
where possible (e.g. `gpu:TYPE:1` if required by the partition).

```bash
PARTITION=YOUR_GPU_PARTITION
ACCOUNT=YOUR_SLURM_ACCOUNT
CPUS=4
MEM=32G
GPU_REQUEST=gpu:1
SMOKE_TIME=00:15:00
TRAIN_TIME=12:00:00
RUN_ROOT="$BASE/runs/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$RUN_ROOT/logs"
printf 'RUN_ROOT=%s\n' "$RUN_ROOT"
resources=(--partition="$PARTITION" --account="$ACCOUNT" --nodes=1 --ntasks=1
           --gres="$GPU_REQUEST" --cpus-per-task="$CPUS" --mem="$MEM")

SMOKE_V1=$(sbatch --parsable "${resources[@]}" --time="$SMOKE_TIME" \
  --job-name=acras-smoke-v1 --output="$RUN_ROOT/logs/%x-%j.log" \
  "$launcher" v1 smoke "$PARQUETS" "$RUN_ROOT")
SMOKE_V2=$(sbatch --parsable "${resources[@]}" --time="$SMOKE_TIME" \
  --job-name=acras-smoke-v2 --output="$RUN_ROOT/logs/%x-%j.log" \
  "$launcher" v2 smoke "$PARQUETS" "$RUN_ROOT")
squeue -u "$USER"
sacct -j "${SMOKE_V1%%;*},${SMOKE_V2%%;*}" --format=JobID,JobName,State,Elapsed,MaxRSS,ExitCode
```

Wait for both jobs to show `COMPLETED` / `0:0`. Check that the logs show a CUDA
device, GPU name, and finite validation loss. Check for both
`$RUN_ROOT/smoke/{v1,v2}/best.pt` and `metrics.json`. Smoke metrics are not
comparable to full-run metrics. Then submit the full runs:

```bash
V1=$(sbatch --parsable "${resources[@]}" --time="$TRAIN_TIME" \
  --job-name=acras-v1 --output="$RUN_ROOT/logs/%x-%j.log" \
  "$launcher" v1 full "$PARQUETS" "$RUN_ROOT")
V2=$(sbatch --parsable "${resources[@]}" --time="$TRAIN_TIME" \
  --job-name=acras-v2 --output="$RUN_ROOT/logs/%x-%j.log" \
  "$launcher" v2 full "$PARQUETS" "$RUN_ROOT")
squeue -j "${V1%%;*},${V2%%;*}"
sacct -j "${V1%%;*},${V2%%;*}" --format=JobID,JobName,State,Elapsed,MaxRSS,ExitCode
tail -f "$RUN_ROOT/logs/acras-v1-${V1%%;*}.log"  # Ctrl-C only stops tail.
```

### 5. Compare the saved checkpoints and retrieve results

After both full jobs complete, run comparison on an allocated compute node
from `$PROJECT`. The checkpoints contain absolute cluster dataset paths, so run
inference on SCITAS before retrieving results:

```bash
MPLBACKEND=Agg srun "${resources[@]}" --time=01:00:00 \
  uv run --locked --no-sync --offline python -u scripts/compare_cnn.py \
  --root "$RUN_ROOT" --device cuda
```

Back on your local machine, use the run identifier printed at submission:

```bash
RUN_ID=YOUR_RUN_ID
mkdir -p "outputs/scitas/$RUN_ID"
rsync -rt --ignore-existing "$REMOTE:$BASE/runs/$RUN_ID/" "outputs/scitas/$RUN_ID/"
```

## SCITAS: three-day GPU experiment

See the [SCITAS comparison of three and twelve training days](scitas-cnn-results.md)
for validation results and Slurm runtimes for both models.

The `three_day` profile selects the first, a middle, and the last day of the
12-day training set: **2025-11-16**, **2026-04-16**, and **2026-10-16**. It
reuses the exact **2026-03-23** and **2026-09-21** validation files. Both models
use the same settings as their 12-day counterparts, including the 50-epoch cap
and early-stopping patience of three. The normalization procedure is unchanged:
its statistics are fitted anew on the three training days only. The trainer
still checks split disjointness using actual local window dates.

Transfer the following source files together, preserving their paths, into a
fresh project directory on SCITAS. Reuse the five original processed Parquet
files from the 12-day experiment (transfer them only if they are not already
available on the cluster).

```text
configs/cnn.yaml
docs/models/README.md
scripts/train_cnn.py
src/acras/__init__.py
src/acras/paths.py
src/acras/models/cnn.py
```

From the new project root on the SCITAS login node, materialize the dedicated
launcher and check its syntax:

```bash
launcher="$PWD/scripts/train_cnn_scitas_three_day.sbatch"
awk '{sub(/\r$/, "")} /^<!-- three-day-sbatch-end -->/{exit} in_block && !/^```/{print} /^<!-- three-day-sbatch-begin -->/{in_block=1}' \
  docs/models/README.md > "$launcher"
test -s "$launcher" && bash -n "$launcher"
```

<!-- three-day-sbatch-begin -->
```bash
#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 || ( ${1:-} != v1 && ${1:-} != v2 ) ]]; then
    echo 'Usage: train_cnn_scitas_three_day.sbatch {v1|v2} DATASET_DIR THREE_DAY_RUN_ROOT' >&2
    exit 2
fi
model=$1
dataset_dir=$2
run_root=$3
if [[ "$dataset_dir" != /* || ! -d "$dataset_dir" || "$run_root" != /* || ! -d "$run_root" ]]; then
    echo 'Use absolute paths to the existing dataset and three-day run directories.' >&2
    exit 2
fi

cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
python="${ACRAS_CUDA_VENV:-$HOME/acras-env/.venv}/bin/python"
test -x "$python"
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
nvidia-smi
"$python" -c 'import sys, torch; sys.exit(0 if torch.version.cuda == "12.6" and torch.cuda.is_available() else "Expected the CUDA 12.6 PyTorch build and a visible GPU")'

output_dir="$run_root/$model"
mkdir -- "$output_dir"
exec "$python" -u scripts/train_cnn.py \
    experiment=three_day "model=$model" device=cuda "dataset_dir=$dataset_dir" \
    "output_dir=$output_dir"
```
<!-- three-day-sbatch-end -->

Set `PARQUETS` to the directory from the 12-day run, and use the same
course-approved account and L40S GPU partition/resource syntax. From the
three-day project root, run:

```bash
PARQUETS="/work/cs-433/$USER/acras/parquets"
read -r -p 'SCITAS Slurm account: ' ACCOUNT
read -r -p 'SCITAS L40S partition: ' PARTITION
read -r -p 'Slurm L40S GPU request (as used for the 12-day runs): ' GPU_REQUEST
mkdir -p "$HOME/acras-three-day/runs"
RUN_ROOT=$(mktemp -d "$HOME/acras-three-day/runs/run.XXXXXXXX")
mkdir "$RUN_ROOT/logs"
resources=(--account="$ACCOUNT" --partition="$PARTITION" --nodes=1 --ntasks=1
           --gres="$GPU_REQUEST" --cpus-per-task=4 --mem=32G --time=12:00:00)
sbatch "${resources[@]}" --job-name=acras-three-day-v1 \
  --output="$RUN_ROOT/logs/%x-%j.log" "$launcher" v1 "$PARQUETS" "$RUN_ROOT"
sbatch "${resources[@]}" --job-name=acras-three-day-v2 \
  --output="$RUN_ROOT/logs/%x-%j.log" "$launcher" v2 "$PARQUETS" "$RUN_ROOT"
```

The jobs write to `$RUN_ROOT/v1` and `$RUN_ROOT/v2`; the launcher refuses to
reuse either model directory. The dedicated launcher uses the existing CUDA 12.6
virtual environment directly and does not sync or install packages. Set and
export `ACRAS_CUDA_VENV` before submission if the environment is outside
`$HOME/acras-env/.venv`.

## Evaluation

Generate training and validation history plots from the saved metrics:

```powershell
uv run python scripts/evaluate_cnn.py
```

To also run checkpoint inference on the saved validation partition:

```powershell
uv run python scripts/evaluate_cnn.py --inference
```

Inference reconstructs the model and split from the checkpoint configuration
and uses its saved normalization. Older checkpoints default to v1. Inference
requires the original input files and defaults to CPU;
use `--device` to select another PyTorch device. Use `--metrics`, `--checkpoint`,
and `--output-dir` to override the default paths. Plots are saved under
`outputs/cnn/evaluation/` by default. History plots cover loss, F1, and average
precision; inference adds precision-recall, threshold-score and confusion-matrix
plots, `validation_metrics.json`, and `threshold_comparison.csv`.

Training history metrics and the confusion matrix use a probability threshold of
0.5. Inference compares thresholds 0.2 through 0.7 in steps of 0.1 and also
reports a curve from 0 to 1 in steps of 0.01. Lowering the threshold changes the
precision/recall tradeoff; average precision summarizes the precision-recall
curve across thresholds.

## Exploratory results

The original CNN v1 single-day run produced these validation results:

| Threshold | Precision | Recall | F1 |
| --- | --- | --- | --- |
| 0.5 | 0.7586 | 0.3367 | 0.4664 |
| 0.3 | 0.6081 | 0.4592 | 0.5233 |

![Training and validation loss](figures/loss.png)

Validation loss fluctuates and reaches its minimum of 0.3581 at epoch 20.

![Validation precision-recall curve](figures/precision_recall.png)

Validation Average Precision is 0.6081, showing preliminary discrimination between
positive and negative windows.

![Validation threshold scores](figures/threshold_scores.png)

Threshold 0.3 achieves F1 = 0.5233 compared with 0.4664 at threshold 0.5, with
higher recall but more false positives.

These are exploratory single-day validation results, not independent test
performance. A single day cannot establish generalization, class imbalance affects
the metrics, and proximity labels are only a proxy for audibility. Multi-day
evaluation on disjoint days is planned.

## CNN v1 versus CNN v2

The earlier single-day comparison ran CNN v1 and CNN v2 on the same 2026-09-16 data.
The chronological 80/20 split contains 4,474 training windows and 1,119
validation windows (196 positives). Both models trained on CPU for 20 epochs
with the same batch order (seed 42), training-only normalization, and default
hyperparameters. The original v1 run above used a different shuffling setup.

The comparison writes `results.csv`, three plots under the selected output
root's `figures/` directory (validation loss, precision-recall, and F1 by
threshold), and an `evaluation/` directory inside each model's output directory.

| Model | Best epoch | Validation loss | Average precision | Precision at 0.5 | Recall at 0.5 | F1 at 0.5 | F1 at 0.3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN v1 | 18 | 0.3521 | 0.6034 | 0.7143 | 0.3316 | 0.4530 | 0.5296 |
| CNN v2 | 16 | 0.3450 | 0.6088 | 0.7041 | 0.3520 | 0.4694 | 0.5230 |

CNN v2 had slightly lower validation loss and higher average precision. Its F1
was higher at 0.5 and lower at 0.3. Both checkpoints were selected by minimum
loss on the same validation split used for this table. One day and one seed
are not enough to tell whether the difference holds on other days or runs.
The comparison also cannot isolate the effect of batch normalization from the
changes in depth and channel counts.

## Tests

Run the synthetic model, evaluation, and comparison tests from the repository root:

```bash
uv run --locked pytest tests/test_cnn.py tests/test_evaluate_cnn.py tests/test_compare_cnn.py
```

## Convolution kernel diagnostics

This read-only check used the existing single-day comparison checkpoints
(`outputs/cnn_comparison/{v1,v2}/best.pt`, epochs 18 and 16), not multi-day
checkpoints. Both were run in evaluation mode on all 1,119 chronological
validation windows from 2026-09-16 (196 proxy positives), using their stored
normalization. Additional checks used 128 windows per date on 2026-03-23 and
2026-09-21, sampled equally by station and proxy class.

All convolutions use a **3 × 3** kernel, stride **1 × 1**, and padding **1 × 1**.
The convolution output is shown before normalization, ReLU or pooling. Each
block ends with ceil-mode 2 × 2 max pooling; v2 adds batch normalization
before ReLU.

| Model / layer | Channels in → out | Conv output for `(1, 1, 30, 801)` | Weight RMS / max abs | Weights above 5 × RMS | Synthetic weight-gradient L2 / nonzero filters |
| --- | ---: | --- | ---: | ---: | ---: |
| v1 `features.0` | 1 → 16 | `(1, 16, 30, 801)` | 0.205 / 0.398 | 0 | 7.03 / 16 of 16 |
| v1 `features.3` | 16 → 32 | `(1, 32, 15, 401)` | 0.072 / 0.453 | 13 | 18.89 / 26 of 32 |
| v1 `features.6` | 32 → 64 | `(1, 64, 8, 201)` | 0.071 / 0.553 | 81 | 3.56 / 37 of 64 |
| v2 `features.0` | 1 → 32 | `(1, 32, 30, 801)` | 0.205 / 0.466 | 0 | 27.42 / 32 of 32 |
| v2 `features.4` | 32 → 64 | `(1, 64, 15, 401)` | 0.056 / 0.300 | 6 | 17.51 / 42 of 64 |

No convolution weights or biases contained NaN or Inf, and no weight filter
had zero variance. Deeper layers have some large relative coefficients but
all absolute weights were below 0.56 and all observed feature maps were finite.
The backward pass on four synthetic spectra gave finite, nonzero gradients
through every convolution and back to the input. Individual zero-gradient
channels on that synthetic batch do not imply a disconnected layer.

No initial tensors were saved. A fresh CPU model built with the recorded seed
is a **reference only**: the relative weight change `‖W−Wref‖/‖Wref‖` was
0.17 / 1.06 / 1.82 for v1 and 0.33 / 1.35 for v2, shallow to deep. The saved
seed does not establish an exact reconstruction of the original initialization.

| Model / conv | Raw mean ± SD | Raw range | Post-ReLU mean ± SD | Positive sites | Always-zero ReLU channel IDs |
| --- | ---: | ---: | ---: | ---: | --- |
| v1 / 1 | 0.022 ± 0.747 | −5.37 to 5.49 | 0.273 ± 0.466 | 51.71% | — |
| v1 / 2 | −0.459 ± 1.277 | −29.03 to 6.41 | 0.142 ± 0.439 | 20.56% | 30 |
| v1 / 3 | −0.456 ± 2.717 | −35.08 to 16.35 | 0.615 ± 1.010 | 46.31% | 2, 4, 5, 13, 14, 18, 26, 47 |
| v2 / 1 | −0.011 ± 0.694 | −6.76 to 5.95 | 0.360 ± 0.556 | 48.73% | — |
| v2 / 2 | −0.763 ± 2.738 | −33.59 to 24.56 | 0.421 ± 0.673 | 53.80% | — |

Channel IDs are zero-based. The same nine v1 channels were silent on both
additional dates; v1 conv 2 channel 23 was also silent on the September 21 sample.
On the full validation split, v1 conv 2 channels 0, 2, 8, 14, 20, 23 and conv 3
channels 29, 41 had positive activation at fewer than 0.1% of sites, excluding
the always-zero channels. No v2 channel met that threshold; no nonzero channel
had a global activation range under `1e-5`. The separate older v1 checkpoint
in `outputs/cnn/best.pt` also had finite nonconstant weights and nonzero
layer gradients, with nine always-zero channels on this validation split.

**Example maps.** Columns run low to high in frequency; rows advance in time.
Values are block-averaged first-layer ReLU activations, quantized from `0`
to `9` on a shared scale within each model. Each pair is from station
`100000050`, one minute apart. The channel was selected for a contrast between
these examples, so the illustration is not a performance estimate.

```text
v1 channel 0, scale 0–2.689          v2 channel 6, scale 0–2.024
proxy negative    proxy positive    proxy negative    proxy positive
3655332100000000  4755533211110000  3654322111100000  3777767665553200
3776422110000000  3987666443432000  3775432111100000  4877755444331000
3876643220000000  4998786554432000  3764421221100000  4978855432222000
3865432221000000  4976655543321000  2545431110000000  4755444332211000
2656531110000000  4866654332210000  2554421000000000  3766544332210000
```

The corresponding 3 × 3 kernels, rounded to three decimals:

```text
v1 channel 0             v2 channel 6
 0.289  0.301 -0.076      0.020  0.065  0.241
 0.365 -0.020  0.096     -0.012  0.277 -0.209
-0.095  0.247  0.312      0.102 -0.166  0.193
```

**Interpretation:** Validation AP was 0.603 for v1 and 0.609 for v2 against
0.175 positive prevalence, with above-prevalence AP at each station. The
networks learned features predictive of the proximity proxy under this split;
v2 used its channels more broadly. These are the same validation windows used
for checkpoint selection. The results do not isolate individual acoustic cues,
establish acoustic audibility, or show a generalization advantage for v2.

## Multi-day dataset audit

**Historical audit finding:** All 15 Parquet files passed structural checks and the date splits are disjoint. The audit recommended holding off because a stored zero can mean either no qualifying jet or missing/unusable aircraft data. The current experiment accepts that limitation and uses May 23 in place of May 16.

### Scope and integrity

- Scanned all **81,417 rows** in `data/processed/window_datasets/30s_stride30s_J_5000m_label6s_complete/`: original training **64,400**, validation **11,489**, May 23 candidate **5,528**. Swapping the May dates would give **67,565** training windows.
- The expected grid runs in 30-second steps between consecutive Europe/Zurich midnights converted to UTC. None of the audited dates crosses a DST transition: each has **2,880 slots per station**, at UTC+01:00 for the November–March dates and UTC+02:00 for the April–October dates. Coverage counts distinct observed slots on this grid.
- No duplicate `(station_id, window_start)` keys, unexpected stations, null/off-grid/out-of-day starts, or invalid ends. All rows contain 30 whole-second sample timestamps exactly one second apart inside the window, binary labels, and non-null, finite LF spectrograms of shape `30 × 801`.
- Actual window dates match the file names. Neither validation date (**2026-03-23**, **2026-09-21**) occurs in the original or proposed training date set. No windows cross local day boundaries.

### Coverage and class balance by date and station

**A** = `100000000`; **B** = `100000050`; **V** = validation; **C** = replacement candidate. Positive rates use retained windows. Missing slots were grouped into consecutive runs, including day edges. Gap times are local with exclusive ends; `24:00` is next midnight. The table shows the first longest gap where several tie.

| Local date | Station | Windows | Pos | Neg | Pos % | Coverage % | Missing slots / runs | Longest gap |
|---|:---:|---:|---:|---:|---:|---:|---:|---|
| 2025-11-16 | A | 2,866 | 529 | 2,337 | 18.46 | 99.51 | 14 / 3 | 22:02:30–22:06:30 |
| 2025-11-16 | B | 2,879 | 829 | 2,050 | 28.79 | 99.97 | 1 / 1 | 00:00–00:00:30 |
| 2025-12-16 | A | 2,863 | 565 | 2,298 | 19.73 | 99.41 | 17 / 3 | 05:25–05:29 |
| 2025-12-16 | B | 2,879 | 840 | 2,039 | 29.18 | 99.97 | 1 / 1 | 00:00–00:00:30 |
| 2026-01-16 | A | 2,864 | 585 | 2,279 | 20.43 | 99.44 | 16 / 3 | 04:45–04:49 |
| 2026-01-16 | B | 2,879 | 926 | 1,953 | 32.16 | 99.97 | 1 / 1 | 23:59:30–24:00 |
| 2026-02-16 | A | 2,869 | 728 | 2,141 | 25.37 | 99.62 | 11 / 3 | 06:05–06:07:30 |
| 2026-02-16 | B | 2,879 | 1,116 | 1,763 | 38.76 | 99.97 | 1 / 1 | 00:00–00:00:30 |
| 2026-03-16 | A | 2,863 | 638 | 2,225 | 22.28 | 99.41 | 17 / 3 | 04:26:30–04:30:30 |
| 2026-03-16 | B | 2,879 | 890 | 1,989 | 30.91 | 99.97 | 1 / 1 | 00:00–00:00:30 |
| 2026-03-23 **V** | A | 2,867 | 516 | 2,351 | 18.00 | 99.55 | 13 / 3 | 22:13:30–22:17:30 |
| 2026-03-23 **V** | B | 2,879 | 749 | 2,130 | 26.02 | 99.97 | 1 / 1 | 00:00–00:00:30 |
| 2026-04-16 | A | 2,866 | 474 | 2,392 | 16.54 | 99.51 | 14 / 3 | 16:57–17:01 |
| 2026-04-16 | B | 2,879 | 689 | 2,190 | 23.93 | 99.97 | 1 / 1 | 00:00–00:00:30 |
| 2026-05-16 | A | 2,363 | 401 | 1,962 | 16.97 | 82.05 | 517 / 46 | 07:35:30–07:46 |
| 2026-05-16 | B | 0 | 0 | 0 | — | 0.00 | 2,880 / 1 | 00:00–24:00 |
| 2026-05-23 **C** | A | 2,649 | 356 | 2,293 | 13.44 | 91.98 | 231 / 23 | 01:03:30–01:09 |
| 2026-05-23 **C** | B | 2,879 | 558 | 2,321 | 19.38 | 99.97 | 1 / 1 | 00:00–00:00:30 |
| 2026-06-16 | A | 2,633 | 314 | 2,319 | 11.93 | 91.42 | 247 / 24 | 03:32–03:42 |
| 2026-06-16 | B | 2,879 | 476 | 2,403 | 16.53 | 99.97 | 1 / 1 | 00:00–00:00:30 |
| 2026-07-16 | A | 2,623 | 498 | 2,125 | 18.99 | 91.08 | 257 / 25 | 07:22:30–07:33 |
| 2026-07-16 | B | 2,856 | 868 | 1,988 | 30.39 | 99.17 | 24 / 5 | 06:22:30–06:28 |
| 2026-08-16 | A | 2,866 | 520 | 2,346 | 18.14 | 99.51 | 14 / 4 | 23:05:30–23:09:30 |
| 2026-08-16 | B | 2,879 | 756 | 2,123 | 26.26 | 99.97 | 1 / 1 | 00:00–00:00:30 |
| 2026-09-16 | A | 2,860 | 512 | 2,348 | 17.90 | 99.31 | 20 / 5 | 04:31–04:35 |
| 2026-09-16 | B | 2,733 | 761 | 1,972 | 27.84 | 94.90 | 147 / 7 | 08:15–08:45 |
| 2026-09-21 **V** | A | 2,863 | 502 | 2,361 | 17.53 | 99.41 | 17 / 3 | 16:54:30–17:00 |
| 2026-09-21 **V** | B | 2,880 | 704 | 2,176 | 24.44 | 100.00 | 0 / 0 | — |
| 2026-10-16 | A | 2,364 | 480 | 1,884 | 20.30 | 82.08 | 516 / 46 | 22:48–22:59 |
| 2026-10-16 | B | 2,879 | 885 | 1,994 | 30.74 | 99.97 | 1 / 1 | 00:00–00:00:30 |

Both classes occur at both stations on both validation dates, with positives throughout the daytime. Pooled validation positive rates are **17.77% A / 25.23% B** versus **18.98% / 28.69%** in the original training set and **18.68% / 27.91%** after the proposed swap. Report validation by station and date as well as pooled; positives are the minority and prevalence differs by station.

### Low-coverage days

The [window builder](../../src/acras/data/window_dataset.py) derives its station list from SONIC and retains only windows with 30 SONIC samples. Aircraft matching affects labels, not window retention. The gaps show missing **complete SONIC windows**; the Parquets cannot pinpoint the upstream cause.

- **May 16:** A loses 517 slots across the day, many in five-minute or longer runs; B has no retained windows.
- **May 23 and June 16:** A's gaps concentrate overnight and in the morning. From 06:00 to 07:00, A retains 68 of 120 slots on May 23 and 70 on June 16, versus all 120 at B on both dates. No slots are missing at both stations on May 23; one is missing at both on June 16.
- **July 16:** A loses 257 slots across the day; B loses 24, including a morning gap. Only three slots are missing at both stations.
- **October 16:** A loses 516 slots across the day and evening; B loses only the first slot. Also flag **September 16**, when B has a 30-minute morning gap and only 94.90% coverage.

### Label provenance and May decision

The [labeler](../../src/acras/data/window_dataset.py) looks for a jet within `< 5,000 m` in `[window_end − 6 s, window_end)`. Every unmatched window becomes `0`, with no field recording observation availability or match evidence. The [aircraft loader](../../src/acras/data/loader.py) drops empty FLIGHTS snapshots when flattening per-aircraft rows. Missing observations, received empty snapshots, and true absence of qualifying jets can therefore produce the same stored value. An unknown engine type or missing distance inputs can also prevent a match. Source FLIGHTS messages, aircraft-observation CSVs, and feed-health logs were outside the inspected scope, so this audit cannot confirm an outage or establish the reliability of individual negatives.

As an indirect check, between 06:00 and 22:00 the longest run with both stations present and both labels zero was 28 minutes on May 23 (18:25:30–18:53:30), versus 36 minutes June 16, 30 July 16, 35.5 October 16, and 22.5 / 26.5 minutes on the validation dates. These runs are candidates for a feed check, not evidence of outages. May 16 has no second-station comparison.

**Prefer May 23 provisionally.** The swap gains 3,165 windows, raises combined coverage from **41.02% to 95.97%**, restores B, and more than halves A's missing slots. May 23 has positives at both stations across the day, but A's positive rate is also lower on the 2,204 local clock slots retained on both dates: **309 (14.02%)** versus **387 (17.56%)** on May 16. The difference is not explained solely by which clock slots were retained; real traffic differences and missed aircraft observations are both plausible. The coverage gain is verified; a label-quality gain is not.

The audit's proposed follow-up was to obtain FLIGHTS availability summaries and check the reliability of positives and negatives. That follow-up is deferred for this proxy-label experiment.
