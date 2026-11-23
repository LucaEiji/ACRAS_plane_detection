# CNN baseline

The CNN baseline classifies ACRAS low-frequency (LF) acoustic spectrogram windows
as aircraft-proximity positive or negative. The label is based on nearby aircraft
observations, not confirmed acoustic audibility. With the default dataset settings,
a positive label means a selected aircraft was within 5 km during the final six
seconds of the window. See [dataset creation](../../scripts/README.md#create-the-window-dataset)
for the labeling settings.

## Architecture

The baseline takes input shaped `(batch, 1, 30, 801)` and uses three Conv2D
blocks with 16, 32, and 64 channels. Each block has ReLU and MaxPool2D, followed
by global average pooling, dropout, and a linear layer producing one logit.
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
zero weight decay, and dropout 0.3.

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

## Evaluation

Generate training and validation history plots from the saved metrics:

```powershell
uv run python scripts/evaluate_cnn.py
```

To also run checkpoint inference on the saved validation partition:

```powershell
uv run python scripts/evaluate_cnn.py --inference
```

Inference reconstructs the split from the checkpoint configuration and uses its
saved normalization. It requires the original input files and defaults to CPU;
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

The first single-day run produced these validation results:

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

## Tests

Run the synthetic CNN and evaluation tests from the repository root:

```bash
uv run pytest tests/test_cnn.py tests/test_evaluate_cnn.py
```
