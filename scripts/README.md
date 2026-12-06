# Scripts

Scripts are thin runnable entry points. Run them from the repository root with
`uv run`; reusable implementation belongs under `src/acras/`.

## Train a model

The model class is selected by `training.model_class` in `configs/train.yaml`:

```bash
uv run python scripts/train.py experiments=train_12_months \
  training.model_class=acras.model.my_cnn.MyCNN
```

Use the import path of your PyTorch `nn.Module`. Its constructor must accept
`time_bins`, its input is `(B, 801, time_bins)`, and it must return raw logits
shaped `(B,)`. The dataset and training loop stay unchanged.

Select a dataset implementation in the same way with
`training.dataset_class=acras.data.my_dataset.MyDataset`. The default is
`acras.data.lf_spectrogram_dataset.LfSpectrogramDataset`.
Its constructor must accept `files`, `time_bins`, `mean`, and `std`; it must
provide `fit_normalization()` returning `(mean, std)` and yield `(inputs, label)`
tensors. Normalization is fitted on training files only. Daily Parquet files
with a binary `label` column and day-based splits are still required.

## Replay evaluation

Evaluate a checkpoint on days with raw SONIC data and prepared aircraft CSVs:

```bash
uv run python scripts/evaluate_replay.py \
  checkpoint=outputs/training/<run>/best.pt \
  'eval_days=[2026-03-23]'
```

Settings are in `configs/evaluate_replay.yaml` and can be overridden with `key=value`:

| Setting | Default | Meaning |
| --- | --- | --- |
| `checkpoint` | Required | Trained model checkpoint; supplies model and normalization |
| `eval_days` | Required | Days to evaluate, as `[YYYY-MM-DD,...]` |
| `raw_dir`, `raw_suffix` | `data/raw`, `""` | Raw day directory and optional suffix |
| `aircraft_dir` | `data/interim/aircraft_observations` | Prepared daily aircraft CSVs |
| `engines_to_track` | `[J]` | Engine types considered positive |
| `device`, `batch_size` | `auto`, `32` | Inference device and batch size |
| `threshold` | `0.5` | Score threshold for a detection |
| `radius_m` | `5000` | Distance threshold for tracked aircraft |
| `false_positive_radius_m` | `null` | Optional exclusion radius; `null` uses `radius_m` |
| `gap_seconds` | `[0,1,2]` | Causal score tolerances in seconds |
| `save_plots` | `true` | Save evaluation plots |
| `output_dir` | `outputs/replay_evaluation/<timestamp>` | Directory for results and configuration |

The script saves `results.json`, the resolved `config.yaml` and, when enabled,
figures. Select the threshold and tolerances on validation days before evaluating
held-out test days.

## Download ACRAS data

Download a full day for both default stations (ACRAS-1 and ACRAS-2):

```bash
uv run python scripts/download_acras_days.py 'dates=[2026-09-16]'
```

For selected, non-consecutive days:

```bash
uv run python scripts/download_acras_days.py 'dates=[2026-09-16,2026-09-20,2026-10-03]'
```

Days are downloaded sequentially, with duplicates removed. Each day keeps its
own folder and manifest. The API key is requested once before starting.

All channels are included by default: `FLIGHTS`, `METEO`, `SONIC`.
To select a subset (case-insensitive):

```bash
uv run python scripts/download_acras_days.py 'dates=[2026-09-16]' \
  'channels=[FLIGHTS,SONIC]'
```

### Experiment presets

Use the 12-month date selection instead of specifying `dates`:

```bash
uv run python scripts/download_acras_days.py experiments=download_12_months
```

The preset overrides dates in the download config; other settings stay unchanged
unless overridden on the command line. Add `--cfg job --resolve` to preview
without downloading. Confirm replay availability first. See
[configuration experiments](../configs/README.md#experiments) for details.

### Output

Files are saved under `data/raw/` as ten-minute JSONL chunks plus a manifest:

| Channels | Directory |
| --- | --- |
| All | `acras_2026-09-16/` |
| SONIC | `acras_2026-09-16_sonic/` |
| FLIGHTS + SONIC | `acras_2026-09-16_flights_sonic/` |

Channel order and duplicates do not affect naming. Raw waveforms are not downloaded.

### Options and defaults

Settings are in `configs/download_acras.yaml`:

- `dates=[YYYY-MM-DD,...]`: required unless supplied by an experiment; dates need not be consecutive.
- `channels=[FLIGHTS,METEO,SONIC]`: defaults to all three.
- `station_ids=[100000000,100000050]`: default stations.
- `output_dir=data/raw`: parent directory for daily folders.
- Server, zone, and timezone live in `src/acras/constants.py`.

Enter your API key at the hidden prompt. It is never saved. Rerun the same command
to resume missing chunks. The manifest prevents mixing selections in one directory.

**Note**: The API accepts at most 600 seconds (10 minutes) per replay request without
raw audio, so a standard 24-hour day is downloaded as 144 JSONL chunks.

## Prepare aircraft observations

After downloading the selected days, run from the repository root:

```bash
uv run python scripts/prepare_aircraft_observations.py 'dates=[2026-09-16,2026-09-20]'
```

This reads each `data/raw/acras_<date>/` folder and writes one CSV per day to
`data/interim/aircraft_observations/<date>.csv`. Rerunning replaces those CSVs.
It extracts flights, removes duplicate aircraft snapshots, and adds engine types
and station distances. No windows or labels are created at this stage.

Days are processed sequentially, with duplicates removed. To reuse the download
date preset, pass `experiments=download_12_months` instead of `dates=[...]`.

Configuration lives in `configs/prepare_aircraft_observations.yaml`. Station IDs are selected
there; coordinates come from the local `src/acras/constants_secret.py` file.
The aircraft lookup is required at `data/raw/aircraft_types.json` by default.

Override paths with Hydra's `key=value` syntax:

```bash
uv run python scripts/prepare_aircraft_observations.py 'dates=[2026-09-16]' \
  raw_suffix=_flights_sonic \
  output_dir=data/interim/my_flights
```

`raw_suffix` is empty by default. Set it only for channel-specific raw folders,
such as `_flights_sonic` for `acras_<date>_flights_sonic/`.

Relative data paths are resolved against the repository root; absolute paths
are also accepted. Only daily CSVs are written: Hydra run folders, configuration
snapshots, and file logging are disabled.

Inspect the resolved configuration without processing data:

```bash
uv run python scripts/prepare_aircraft_observations.py 'dates=[2026-09-16]' --cfg job --resolve
```

## Create the window dataset

After downloading the selected days and preparing their aircraft observations, run:

```bash
uv run python scripts/create_window_dataset.py 'dates=[2026-09-16,2026-09-20]'
```

Settings are in `configs/window_dataset.yaml`. Override any setting using
`key=value` on the command line. Each date covers a local calendar day in
`Europe/Zurich`, like the downloader.

Days run sequentially and produce separate Parquet files. You can also use
`experiments=download_12_months` instead of `dates=[...]`.

### Options and defaults

| Setting | Default | Meaning |
| --- | --- | --- |
| `dates` | Required or supplied by an experiment | Selected days, as `[YYYY-MM-DD,...]` |
| `window_seconds` | `30` | Length of each window in seconds |
| `stride` | `30` | Seconds between window starts |
| `distance_threshold_m` | `5000` | Aircraft must be closer than this distance |
| `label_interval_seconds` | `6` | Final seconds of each window checked for aircraft |
| `engine_types` | `[J]` | Aircraft engine types that count toward label 1 |
| `features` | `[lf_spectrogram]` | SONIC arrays to keep in each window |
| `remove_incomplete_windows` | `true` | Require `window_seconds` SONIC samples, assuming one per second |

The distance threshold is an initial choice, not a validated rule. Stations
are taken from the SONIC data. Paths can also be overridden with `aircraft_dir`,
`raw_dir`, and `output_dir`. Use `raw_suffix=_flights_sonic` only for raw folders
named `acras_<date>_flights_sonic/`; otherwise leave it empty.

### Aircraft engine types

| Code | Meaning |
| --- | --- |
| `J` | Jet |
| `P` | Piston |
| `T` | Turboprop or turboshaft (including turbine helicopters) |
| `E` | Electric |
| `R` | Rocket |
| `M` | Motorglider category in the supplied aircraft lookup |
| `-` | Unspecified, no engine, or missing from the lookup |

For example, count jets and turbine-powered propeller aircraft/helicopters:

```bash
uv run python scripts/create_window_dataset.py 'dates=[2026-09-16]' \
  'engine_types=[J,T]'
```

These codes select aircraft used for labeling; they do not filter acoustic data.
A window gets label 1 if a selected aircraft is within the distance threshold
in its **final `label_interval_seconds` seconds** (default: 6). Otherwise it gets 0, including when aircraft
observations are missing. Grounded aircraft are not excluded.

### Features

| Feature | Included by default | Content |
| --- | --- | --- |
| `lf_spectrogram` | Yes | Full low-frequency spectra |
| `vlf_spectrogram` | No | Full very-low-frequency spectra |
| `lf_azimuth`, `vlf_azimuth` | No | Azimuth arrays |
| `lf_elevation`, `vlf_elevation` | No | Elevation arrays |

Requested bands and fields must exist in the raw data.

Spectra are stored as time × frequency lists without averaging, padding, or
interpolation. Each window also includes `sample_times`, `sample_count`,
`station_id`, `window_start`, `window_end`, and `label`.

To keep both spectrograms, use a separate output directory to avoid replacing
an LF-only dataset:

```bash
uv run python scripts/create_window_dataset.py 'dates=[2026-09-16]' \
  'features=[lf_spectrogram,vlf_spectrogram]' \
  output_dir=data/processed/window_datasets_lf_vlf
```

### Window size and stride

Both currently default to 30 seconds. To change the size without overlap,
set both values:

```bash
uv run python scripts/create_window_dataset.py 'dates=[2026-09-16]' \
  window_seconds=60 stride=60
```

For overlapping 30-second windows starting every 10 seconds, use `stride=10`.
Smaller strides repeat samples and increase dataset size and memory use.

To change the distance threshold and keep windows with missing samples:

```bash
uv run python scripts/create_window_dataset.py 'dates=[2026-09-16]' \
  distance_threshold_m=1500 remove_incomplete_windows=false
```

### Window examples

![Acoustic windows with different window sizes, strides, and labeling intervals](../docs/images/acoustic-window-examples.png)

Examples showing how window size, stride, and labeling interval affect the dataset.

### Output

Results are saved as:

```text
data/processed/window_datasets/30s_stride30s_J_5000m_label6s_complete/2026-09-16.parquet
```

The folder records window length, stride, engine types, distance threshold, label interval, and
whether incomplete windows are removed (`complete`) or kept (`all`). Rerunning the same
variant and date replaces its file. Use another `output_dir` when experimenting
with different features or input datasets.

Inspect the configuration without creating a dataset:

```bash
uv run python scripts/create_window_dataset.py 'dates=[2026-09-16]' --cfg job --resolve
```

No Hydra run folders or log files are created.
