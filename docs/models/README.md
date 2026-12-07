# CNN experiments on ACRAS

The CNNs predict an aircraft-proximity label from a 30-second LF spectrogram.
Both take `(batch, 1, 30, 801)` inputs and return one logit per window.
Each block uses a padded 3 × 3 convolution, ReLU and 2 × 2 max pooling.
v1 has three blocks (16, 32, 64 channels); v2 has two (32, 64) with batch
normalization before ReLU. Both finish with global average pooling, dropout
and a linear classifier. See [`cnn.py`](../../src/acras/models/cnn.py).

## Training

From the project root, run `uv sync --locked`. Use daily Parquets with
`lf_spectrogram`, `label`, and timezone-aware window timestamps. See
[window preparation](../../scripts/README.md#create-the-window-dataset).
The historical dataset uses 30 s windows at stride 30 s, labeled positive
for a jet within the 5 km radius during the final six seconds. Data collection
presets are in [`configs/experiments/`](../../configs/experiments/).

| Profile | Training dates | Windows |
| --- | --- | ---: |
| `three_day` | 2025-11-16, 2026-04-16, 2026-10-16 | 16,733 |
| `multi_day` | The 16th of each month from November 2025 to October 2026; May 23 replaces May 16 | 67,565 |

Both profiles validate on 2026-03-23 and 2026-09-21 (11,489 windows). There
is no test split. The date checks use Europe/Zurich. The spectrogram mean
and standard deviation are fitted on training data only.

```bash
uv run --locked python scripts/train_cnn.py experiment=three_day cnn_variant=v1
uv run --locked python scripts/train_cnn.py experiment=three_day cnn_variant=v2
uv run --locked python scripts/train_cnn.py experiment=multi_day cnn_variant=v1
uv run --locked python scripts/train_cnn.py experiment=multi_day cnn_variant=v2
```

[`configs/cnn.yaml`](../../configs/cnn.yaml) sets seed 42, batch size 32,
Adam (learning rate 0.001), BCE with logits and dropout 0.3. Training stops
after three epochs without a lower validation loss, or after 50 epochs.
Each run writes `metrics.json` and the best-by-validation-loss `best.pt`,
including training settings and normalization. Append `--cfg job --resolve`
to preview settings. Override `dataset_dir` or `output_dir` as needed. The
`legacy` profile supports custom splits and a chronological `mode=single_day`.

On SCITAS, use an approved Slurm GPU allocation and private storage for the
Parquets and outputs. Add `device=cuda` to the commands above; no CPU fallback
is used for an explicit CUDA request. To smoke-test on a new output directory,
add `smoke_test=true epochs=1`. The archived runs used an L40S with CUDA 12.6.

## Evaluation

- [Historical SCITAS results](scitas-cnn-results.md): 3 vs. 12 training days,
  using the labeled Parquet windows for classification and error analysis.

```bash
uv run --locked python scripts/compare_cnn.py --root outputs/cnn_comparison_three_day
uv run --locked python scripts/evaluate_cnn.py --inference \
  --metrics outputs/cnn_comparison_three_day/v1/metrics.json \
  --checkpoint outputs/cnn_comparison_three_day/v1/best.pt \
  --output-dir outputs/cnn_comparison_three_day/v1/evaluation
```

The first command compares a matched v1/v2 pair; the second evaluates one run.
Omit `--inference` to plot its history without reading the Parquets. Inference
uses the original checkpoint split paths and normalization. To replay the
four historical checkpoints without the original training Parquets, pass the
archive roots (each with `v1/` and `v2/`) and the two validation Parquets in their
original row order:

```bash
uv run --locked python scripts/evaluate_cnn.py --device cuda \
  --compare-scitas outputs/scitas_three_day outputs/scitas_results \
  --validation-dir data/processed/window_datasets/30s_stride30s_J_5000m_label6s_complete \
  --output-dir outputs/scitas_error_analysis_replay
```

Use a new output directory. Compare `reproduction.json` with the saved training
metrics; `error_windows.csv` contains individual decisions for local analysis.
See [the replay caveat](scitas-cnn-results.md#verification-and-scope) for a
known near-threshold CPU/GPU difference.
Keep all inputs, checkpoints and detailed exports private. Only aggregate
tables and figures are included here.

## Local SCITAS error explorer

Open [`sandbox/03_scitas_error_explorer.ipynb`](../../sandbox/03_scitas_error_explorer.ipynb)
in JupyterLab. From the repository root, in a local Python environment:

```bash
python -m pip install jupyterlab ipywidgets numpy pandas pyarrow matplotlib tzdata
python -m jupyterlab --ip=127.0.0.1 sandbox/03_scitas_error_explorer.ipynb
```

Select that environment's Python kernel and run all cells. The notebook reads:

- `outputs/scitas_error_analysis/error_windows.csv`
- `2026-03-23.parquet` and `2026-09-21.parquet` under
  `data/processed/window_datasets/30s_stride30s_J_5000m_label6s_complete/`
  (the original validation Parquets, in their original row order).

These inputs are private and are not included in Git. Clear all cell outputs
before saving the notebook for sharing: the gallery shows private spectra and
individual scores.

## Tests

```bash
MPLBACKEND=Agg uv run --locked pytest
```
