# Scripts

Scripts are thin runnable entry points. Run them from the repository root with
`uv run`; reusable implementation belongs under `src/acras/`.

## Download ACRAS data

Download a full day for both default stations (ACRAS-1 and ACRAS-2):

```bash
uv run python scripts/download_acras_day.py --date 2026-09-16
```

All channels are included by default: `FLIGHTS`, `METEO`, `SONIC`.
To select a subset (case-insensitive):

```bash
uv run python scripts/download_acras_day.py --date 2026-09-16 \
  --channels FLIGHTS SONIC
```

### Output

Files are saved under `data/raw/` as ten-minute JSONL chunks plus a manifest:

| Channels | Directory |
| --- | --- |
| All | `acras_2026-09-16/` |
| SONIC | `acras_2026-09-16_sonic/` |
| FLIGHTS + SONIC | `acras_2026-09-16_flights_sonic/` |

Channel order and duplicates do not affect naming. Raw waveforms are not downloaded.

### Options and defaults

- `--date YYYY-MM-DD`: required.
- `--channels NAME [NAME ...]`: select channels; defaults to all three.
- `--stations ID [ID ...]`: defaults to `100000000` and `100000050`.
- `--output PATH`: override the directory; use separate paths for different selections.
- Server, zone, timezone, and defaults live in `src/acras/constants.py`.

Enter your API key at the hidden prompt. It is never saved. Rerun the same command
to resume missing chunks. The manifest prevents mixing selections in one directory.

**Note**: The API accepts at most 600 seconds (10 minutes) per replay request without
raw audio, so a standard 24-hour day is downloaded as 144 JSONL chunks.

## Prepare aircraft observations

After downloading a day, run from the repository root:

```bash
uv run python scripts/prepare_aircraft_observations.py date=2026-09-16
```

This reads `data/raw/acras_2026-09-16/chunk_*.jsonl` and writes
`data/interim/aircraft_observations/2026-09-16.csv`. Rerunning replaces the CSV.
It extracts flights, removes duplicate aircraft snapshots, and adds engine types
and station distances. No windows or labels are created at this stage.

Configuration lives in `configs/prepare_data.yaml`. Station IDs are selected
there; coordinates come from the local `src/acras/constants_secret.py` file.
The aircraft lookup is required at `data/raw/aircraft_types.json` by default.

Override paths with Hydra's `key=value` syntax:

```bash
uv run python scripts/prepare_aircraft_observations.py date=2026-09-16 \
  raw_dir=data/raw/acras_2026-09-16_flights_sonic \
  output_file=data/interim/my_flights.csv
```

Relative data paths are resolved against the repository root; absolute paths
are also accepted. Only the CSV is written: Hydra run folders, configuration
snapshots, and file logging are disabled.

Inspect the resolved configuration without processing data:

```bash
uv run python scripts/prepare_aircraft_observations.py date=2026-09-16 --cfg job --resolve
```

## Create the window dataset

After downloading the day and preparing its aircraft observations, run:

```bash
uv run python scripts/create_window_dataset.py date=2026-09-16
```

Settings are in `configs/window_dataset.yaml`. Override any setting using
`key=value` on the command line. The date covers a local calendar day in
`Europe/Zurich`, like the downloader.

### Options and defaults

| Setting | Default | Meaning |
| --- | --- | --- |
| `date` | Required | Downloaded day, as `YYYY-MM-DD` |
| `window_seconds` | `30` | Length of each window in seconds |
| `stride` | `30` | Seconds between window starts |
| `distance_threshold_m` | `5000` | Aircraft must be closer than this distance |
| `label_interval_seconds` | `6` | Final seconds of each window checked for aircraft |
| `engine_types` | `[J]` | Aircraft engine types that count toward label 1 |
| `features` | `[lf_spectrogram]` | SONIC arrays to keep in each window |
| `remove_incomplete_windows` | `true` | Require `window_seconds` SONIC samples, assuming one per second |

The distance threshold is an initial choice, not a validated rule. Stations
are taken from the SONIC data. Paths can also be overridden with `aircraft_file`,
`raw_dir`, and `output_dir`.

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
uv run python scripts/create_window_dataset.py date=2026-09-16 \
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
uv run python scripts/create_window_dataset.py date=2026-09-16 \
  'features=[lf_spectrogram,vlf_spectrogram]' \
  output_dir=data/processed/window_datasets_lf_vlf
```

### Window size and stride

Both currently default to 30 seconds. To change the size without overlap,
set both values:

```bash
uv run python scripts/create_window_dataset.py date=2026-09-16 \
  window_seconds=60 stride=60
```

For overlapping 30-second windows starting every 10 seconds, use `stride=10`.
Smaller strides repeat samples and increase dataset size and memory use.

To change the distance threshold and keep windows with missing samples:

```bash
uv run python scripts/create_window_dataset.py date=2026-09-16 \
  distance_threshold_m=1500 remove_incomplete_windows=false
```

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
uv run python scripts/create_window_dataset.py date=2026-09-16 --cfg job --resolve
```

No Hydra run folders or log files are created.
