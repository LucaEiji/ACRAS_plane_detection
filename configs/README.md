# Configurations

- `download_acras.yaml`: Selected dates, stations, and channels to download.
- `prepare_aircraft_observations.yaml`: Aircraft observation preparation.
- `window_creation.yaml`: Window size, stride, features, and labeling settings.
- `augmentation/random_azimuth_shift.yaml`: Training-only circular azimuth shifts.
- `train.yaml`: Training settings with a selectable `model` config group.
- `evaluate.yaml`: Final held-out evaluation of a selected checkpoint.

The model choices in `model/` are `airplane_cnn` (default) and `cnn_gru`.
Use `model=cnn_gru` to select the CNN–GRU classifier. Both receive tensors
shaped `(batch, time, frequency)` and return one logit per window.
`cnn_gru` also accepts `model.encoder_time_kernels` and
`model.gru_num_layers` overrides. For configuration comparisons, set
`training.evaluate_test=false`; the best checkpoint's validation scores are
saved without evaluating test dates. See [scripts/README.md](../scripts/README.md).

All three scripts use `dates=[YYYY-MM-DD,...]` or a date experiment preset. See
[scripts/README.md](../scripts/README.md) for commands, overrides, and config previews.

## Experiments

`lf_angles_vlf.yaml` is a window-creation preset for LF spectra, LF DOA,
LF elevation and VLF spectra only. It writes to a separate
`data/processed/scitas_windows_lf_angles_vlf` directory. VLF DOA/elevation are
excluded. `SonicFeatureDataset` can read these four inputs and fit separate
training statistics; VLF model integration is a separate step.

Presets in `experiments/` override the main config. `download_12_months.yaml`
selects the 16th of each month from November 2025 to October 2026, mixing
weekdays and weekends. Confirm API replay availability before downloading.
`train_first_of_month.yaml` selects the first day of each month from November
2025 through October 2026 for additional training data. It can be used with
the downloader and both preprocessing scripts.
`all_split_days.yaml` selects those first-of-month dates plus the existing
downloaded days; it does not assign them to train, validation, or test splits.

```bash
uv run python scripts/download_acras_days.py experiments=download_12_months
```

Add `--cfg job --resolve` to preview without downloading.
