# CNN experiments on ACRAS

The CNNs predict an aircraft-proximity label from a 30-second LF spectrogram.
Both take `(batch, 1, 30, 801)` inputs and return one logit per window.
Each block uses a padded 3 × 3 convolution, ReLU and 2 × 2 max pooling.
v1 has three blocks (16, 32, 64 channels); v2 has two (32, 64) with batch
normalization before ReLU. Both finish with global average pooling, dropout
and a linear classifier. See [`cnn.py`](../../src/acras/models/cnn.py).

The reusable [window helpers](../../src/acras/data/cnn_windows.py) load labeled
Parquets, check day-based splits, and normalize spectrograms. They can be used
with the CNNs from Python. These architectures are not wired into the main
training command.

## Historical training setup

The SCITAS runs used 30 s windows at stride 30 s, labeled positive for a jet
within the 5 km radius during the final six seconds. The daily Parquets contain
`lf_spectrogram`, `label`, and timezone-aware window timestamps. See
[window preparation](../../scripts/README.md#create-the-window-dataset) for
the general data pipeline.

| Run | Training dates | Windows |
| --- | --- | ---: |
| 3 days | 2025-11-16, 2026-04-16, 2026-10-16 | 16,733 |
| 12 days | The 16th of each month from November 2025 to October 2026; May 23 replaces May 16 | 67,565 |

Both runs validated on 2026-03-23 and 2026-09-21 (11,489 windows), with no
test split. Splits used Europe/Zurich calendar dates, and the spectrogram mean
and standard deviation were fitted on the training data only.

The jobs used an NVIDIA L40S with CUDA 12.6, seed 42, batch size 32, Adam
(learning rate 0.001), BCE with logits and dropout 0.3. They selected the
checkpoint with the lowest validation loss and stopped after three epochs
without improvement or at 50 epochs.

## Results and reproducibility

The [SCITAS report](scitas-cnn-results.md) records the archived metrics,
figures and error analysis. The original training and evaluation commands,
experiment configuration and plot-generation tools are not included here.
This checkout therefore does not reproduce the runs, regenerate the figures
or recreate the per-window export. The private data and trained weights are
also not included. The notebook below can inspect an existing export locally.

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
uv run --locked pytest tests/test_cnn.py
```
