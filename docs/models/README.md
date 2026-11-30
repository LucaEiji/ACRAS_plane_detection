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
Run commands from the repository root. Settings are in `configs/cnn.yaml` and
can be overridden with Hydra `key=value` arguments. Defaults include multi-day
mode, a 0.2 single-day validation fraction, `Europe/Zurich` timezone, seed 42,
automatic device selection, batch size 32, 20 epochs, learning rate 0.001,
zero weight decay, and dropout 0.3. Set `model=v2` to train CNN v2 and use a
separate `output_dir` for that run. `model=v1` is the default; `channels` applies
to v1 only.

For the first exploratory run on 2026-09-16, using the default processed dataset
path, run in PowerShell:

```powershell
uv run python scripts/train_cnn.py mode=single_day 'train_files=[data/processed/window_datasets/30s_stride30s_J_5000m_label6s_complete/2026-09-16.parquet]'
```

For multi-day training, set `mode=multi_day` and supply lists of prepared files
in `train_files` and `validation_files`; optionally supply `test_files`. Use
different calendar days for each split. Paths can be relative to the repository
root or absolute. The optional test split is evaluated using the checkpoint with
the lowest validation loss.

By default, training saves that checkpoint to `outputs/cnn/best.pt` and epoch
history and optional test metrics to `outputs/cnn/metrics.json`. The checkpoint
includes the configuration and training normalization statistics. Set
`output_dir` to use a different location.

### Matched multi-day experiment

Run from the repository root:

```powershell
uv run --locked python scripts/train_cnn.py experiment=multi_day model=v1
uv run --locked python scripts/train_cnn.py experiment=multi_day model=v2
uv run --locked python scripts/compare_cnn.py --root outputs/cnn_comparison_multi_day
```

The experiment uses 67,565 training windows from 12 dates (the 16th of each
month from November 2025 through October 2026, with May 23 replacing May 16) and
11,489 validation windows from March 23 and September 21, 2026. The trainer
checks that the actual Europe/Zurich calendar dates do not overlap. The
existing aircraft-proximity labels are proxies; missing FLIGHTS observations
can look like negatives.

Both models use the same splits, training-only normalization, seed, optimizer,
and evaluation procedure. They train for at most 50 epochs with patience 3 and
`min_delta=0` on validation loss. Each saves its lowest-validation-loss
checkpoint under `outputs/cnn_comparison_multi_day/<model>/best.pt`. The
comparison accepts runs that stop at different epochs and reports the best
and actual epoch counts. Add `--cfg job --resolve` to preview either run.

Selecting this experiment is optional. Single-day commands keep the original
20-epoch default, no early stopping, and the existing chronological split.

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

The comparison reruns CNN v1 alongside CNN v2 on the same 2026-09-16 data.
The chronological 80/20 split contains 4,474 training windows and 1,119
validation windows (196 positives). Both models trained on CPU for 20 epochs
with the same batch order (seed 42), training-only normalization, and default
hyperparameters. The original v1 run above used a different shuffling setup.

```powershell
$dataset = 'train_files=[data/processed/window_datasets/30s_stride30s_J_5000m_label6s_complete/2026-09-16.parquet]'
foreach ($version in 'v1', 'v2') {
    uv run --locked python scripts/train_cnn.py mode=single_day $dataset "model=$version" epochs=20 device=cpu "output_dir=outputs/cnn_comparison/$version"
}
uv run --locked python scripts/compare_cnn.py
```

The script writes `outputs/cnn_comparison/results.csv`, three plots under
`outputs/cnn_comparison/figures/` (validation loss, precision-recall, and F1 by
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
