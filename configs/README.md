# Configurations

- `download_acras.yaml`: Selected dates, stations, and channels to download.
- `prepare_aircraft_observations.yaml`: Aircraft observation preparation.
- `window_dataset.yaml`: Window size, stride, features, and labeling settings.

All three scripts use `dates=[YYYY-MM-DD,...]` or a date experiment preset. See
[scripts/README.md](../scripts/README.md) for commands, overrides, and config previews.

- `cnn.yaml`: CNN training and data-split profiles; select `cnn_variant=v1` or
  `cnn_variant=v2`.

## Experiments

Presets in `experiments/` override the main config. `download_12_months.yaml`
selects one day per month from December 2025 to November 2026, mixing weekdays
and weekends. Confirm API replay availability before downloading.

```bash
uv run python scripts/download_acras_days.py experiments=download_12_months
```

Add `--cfg job --resolve` to preview without downloading.
