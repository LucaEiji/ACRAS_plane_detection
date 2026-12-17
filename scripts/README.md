# Scripts

Scripts are thin runnable entry points. Run them from the repository root with
`uv run`; reusable implementation belongs under `src/acras/`.

## Train a model

Choose a classifier through the Hydra `model` group. The default is
`model=airplane_cnn`; to train the CNN–GRU classifier, use `model=cnn_gru`:

```bash
uv run python scripts/train.py model=cnn_gru \
  'train_dates=[2026-09-16]' 'val_dates=[2026-09-20]' \
  'test_dates=[2026-10-03]'
```

The CNN–GRU classifier requires `time_bins=30`. Model choices live in
`configs/model/` and declare their Python class with `_target_`. The resolved
model configuration is saved in `best.pt` as `model_config` so the architecture
can be reconstructed before loading its weights. The CNN–GRU configuration
accepts `model.encoder_time_kernels=[3,3,3]`, `[5,3,3]`, or `[5,5,5]` to
change time kernel sizes in its three encoder blocks; frequency kernels remain
`[7,5,3]`. Use `model.gru_num_layers=1` or `2` for GRU depth. The defaults
reproduce the original model. Learning rate and positive-class weighting are
already controlled by `training.learning_rate` and
`training.balance_classes`.

For a training run on Kuma, submit from the repository root after
loading `gcc python py-virtualenv` and installing the project into `.venv` on
the cluster. The batch script loads those same modules and requests
one L40S GPU, 4 CPU cores, 16 GB RAM, and 30 minutes; it checks for CUDA before
training.

Kuma's CUDA 12.6 driver needs a matching PyTorch wheel. After creating `.venv`,
install the project and then select the CUDA 12.6 build explicitly:

```bash
.venv/bin/python -m pip install --no-cache-dir -e .
.venv/bin/python -m pip install --no-cache-dir 'torch==2.14.1' \
  --index-url https://download.pytorch.org/whl/cu126
```

The cross-platform `uv.lock` still resolves PyTorch 2.15.0; do not run
`uv sync` on Kuma because that build requires a newer GPU driver. Replace the
dataset path and date lists with your actual split. For configuration
comparisons, use validation-only mode; the job ID makes each output directory
unique:

```bash
sbatch scripts/train_kuma.sbatch \
  model=cnn_gru 'model.encoder_time_kernels=[5,5,5]' \
  model.gru_num_layers=2 training.learning_rate=0.0003 \
  training.balance_classes=false training.evaluate_test=false \
  dataset_dir=data/processed/scitas_windows/30s_stride30s_J_5000m_label6s_complete \
  'train_dates=[YYYY-MM-DD,YYYY-MM-DD]' \
  'val_dates=[YYYY-MM-DD]'
```

If your SCITAS user has multiple accounts, add `--account=YOUR_ACCOUNT` before
the script path. Other settings can be overridden independently; use
`training.epochs=N` to change the number of epochs. The job log is
`slurm-acras-train-JOBID.out` in the submission directory. A validation-only
run writes `best.pt`, `history.csv`, `validation_metrics.json`,
`validation_predictions.parquet` (with day, row, station, label and score), and
`config.yaml` under `outputs/training/kuma-JOBID/`. Use the saved predictions
to compare decision thresholds without rerunning inference. The trainer does
not resume an interrupted run.

To compare `airplane_cnn`, `cnn_gru`, and `cnn` at learning rates `0.0001`,
`0.0003`, and `0.001`, submit the validation-only array from the repository root:

```bash
sbatch scripts/train_sweep_kuma.sbatch
```

This uses `experiments=splits` and creates nine separate runs under
`outputs/training/sweep-<array-job-id>-<task-id>/`. Before the `cnn` tasks can
run, pull its implementation and add `configs/model/cnn.yaml` with the correct
`_target_` and any required constructor settings. Ensure the split preset and
all prepared datasets are present on Kuma. Override settings after the script
name as needed, for example `training.epochs=10` or `dataset_dir=...`; model,
learning rate, device, output path and validation-only mode are set by the array.
The default resource request is 1 hour 30 minutes per task; adjust it if needed.

After selecting a checkpoint and threshold using validation data, evaluate on
held-out dates in a separate Kuma job:

```bash
sbatch scripts/evaluate_kuma.sbatch \
  checkpoint=outputs/training/kuma-JOBID/best.pt \
  'test_dates=[YYYY-MM-DD]' threshold=0.74
```

Omit `threshold` to use the checkpoint's saved threshold. Evaluation reads the
dataset directory from the training run's `config.yaml`, refuses dates used for
training or validation, and writes its resolved config and
test metrics under `outputs/evaluation/kuma-JOBID/`. A regular full train/test
run remains available with `training.evaluate_test=true` and `test_dates` set;
it also saves the best checkpoint's validation predictions.

Each model must be a PyTorch `nn.Module`. Its constructor must accept
`time_bins`, its input is `(B, time_bins, 801)`, and it must return raw logits
shaped `(B,)`. The dataset and training loop stay unchanged.

Select a dataset implementation in the same way with
`training.dataset_class=acras.data.my_dataset.MyDataset`. The default is
`acras.data.sonic_feature_dataset.SonicFeatureDataset`.
Its constructor must accept `files`, `time_bins`, `mean`, and `std`; it must
provide `fit_normalization()` returning `(mean, std)` and yield `(inputs, label)`
tensors. Normalization is fitted on training files only. Daily Parquet files
with a binary `label` column and day-based splits are still required.

## Replay evaluation

### CNN–GRU with angular summaries

Select `experiments=angular_summaries` with `scripts/train.py` or
`scripts/train_kuma.sbatch`, supplying explicit train/validation dates. The
preset selects `SummaryCNNGRU`, the three LF input columns, the separate
`scitas_windows_lf_angles` dataset directory, and circular DOA augmentation.
For an augmentation-free comparison use `training.train_transform=null`.

The existing LF encoder produces 128 features per second. Separate angular
summary encoders produce 16 DOA and 16 elevation features; a linear projection
and ReLU combine them into 128 features before the shared GRU and classifier.
Both profiles contribute mean, standard deviation, peak-minus-mean, concentration,
and normalized entropy. DOA concentration is circular and uses no absolute angle.
Elevation also contributes a centroid and spread on relative bin positions.
Shape weights are normalized contrast above each profile's minimum, not physical
energy or calibrated probabilities. Flat profiles use uniform weights, avoiding
undefined concentration or entropy.

The summary model config now enables `model.include_peak_features=true`, adding
DOA peak cosine/sine and dominance, and elevation peak position and dominance.
All descriptors are computed independently at each second; the GRU learns their
evolution. Dominance is `(highest - second highest) / highest`, using response
above the minimum. The second peak must be a distinct local maximum more than
`model.peak_exclusion_bins=3` bins away. DOA distance wraps around; elevation
endpoints are eligible. Flat-topped peaks use their descending edge; exact ties
between separated peaks select the first index, with zero dominance indicating
ambiguity. Flat profiles have zero peak position and dominance.

DOA position changes under rotation, so whole-window random rotations now
provide meaningful augmentation for the summary model. The previous descriptors
remain invariant. Use `model.include_peak_features=false` to reproduce the older
model. Python constructor defaults remain false so existing checkpoint configs
restore their original projection dimensions; new Hydra runs enable the features.

Replay inference still accepts LF-only inputs; use the regular held-out
`scripts/evaluate.py` entry point for this multimodal model.

### CNN–GRU with learned angular encoders

Select `experiments=angular_cnn` for the same input features and fusion layout
with learned angular CNNs. DOA uses channels `[16,32]` and kernels `(3,5)`;
elevation uses `[8,16]` and `(3,3)`. Kernel axes are time and angle. Stride is
one, keeping one output per second. DOA padding wraps angle, elevation repeats
edge values, and time uses zero padding. DOA averages over angle after local
temporal processing, while elevation retains three ordered angular regions.
Both branches project to 16 features per second before the shared fusion and
GRU. Whole-window DOA rotations leave the DOA embedding invariant up to floating
point rounding, so augmentation is mathematically redundant for this default
angular CNN architecture.

Tune `model.azimuth_channels`, `model.elevation_channels`,
`model.angular_time_kernel`, `model.azimuth_kernel`, `model.elevation_kernel`,
and `model.angular_embedding_size` through Hydra. Compare models with identical
day splits and training settings. Both reuse the existing LF encoder and the
same multimodal fusion and temporal classification code.

### VLF fusion before the GRU

`experiments=vlf_per_second` selects `VLFCNNGRU` and the four-feature Parquet
dataset (`scitas_windows_lf_angles_vlf`). The existing LF/angular branch returns
128 features per second. `VLFEncoder` uses three Conv/BatchNorm/ReLU blocks,
channels `[16,32,32]`, time kernels `[3,3,3]`, frequency kernels `[7,5,3]`, and
frequency-only pooling `[2,2,2]`. VLF frequency widths are 200 -> 100 -> 50 -> 25.
Its projection returns 32 features per second. Concatenation and a
Linear(160,128)/ReLU layer feed the existing 128-input GRU and classifier.
Each modality uses its own training-fitted normalization; VLF DOA/elevation
are excluded. The preset inherits the fixed splits, seed and deterministic
settings of `angular_comparison`; weighting and angular CNN settings remain
explicit overrides.

```bash
# D, unweighted; B uses azimuth_kernel=7/elevation_kernel=5 with default pooling
# and time kernel; A uses angular_time_kernel=5 with default average pooling.
sbatch scripts/train_kuma.sbatch experiments=vlf_per_second \
  model.angular_time_kernel=5 model.angular_pooling=average_max \
  training.balance_classes=false
```

The batch script's default time limit is still 30 minutes; specify an appropriate
`sbatch --time=...` override for a full run. Configure VLF channels, kernels and
projection via `model.vlf_channels`, `model.vlf_time_kernels`,
`model.vlf_frequency_kernels` and `model.vlf_embedding_size`.

### VLF fusion after separate GRUs

`experiments=vlf_separate_temporal` selects `VLFSeparateGRU` with the same
dataset, CNN encoders, split/training settings and normalization as
`vlf_per_second`. The LF/angular sequence enters the existing 128-input,
128-hidden GRU. VLF enters a separate 32-input, 64-hidden GRU with one layer.
Their final states are concatenated into 192 features, followed by
Linear(192,32)/ReLU/Linear(32,1). The final binary loss trains both branches
jointly; no branch-specific detection heads or fusion rules are used.

Configure `model.vlf_hidden_size`, `model.vlf_gru_num_layers`, and
`model.classifier_hidden_size` independently. Angular settings accept the same
overrides as the first method. The existing model-class checkpoint metadata
restores the appropriate fusion architecture. These methods have different
parameter counts, so comparisons are not capacity matched.
Replay inference remains LF-only for both methods.

Submit both VLF methods with the three retained angular CNN configurations in
one array using `sbatch --exclude=kl020 scripts/train_vlf_kuma.sbatch`.
Tasks 0/1/2 use per-second fusion with D unweighted / B unweighted / A weighted;
tasks 3/4/5 use separate GRUs with the same three configurations. All inherit
learning rate 0.0003, seed 42, deterministic algorithms, 20 epochs, batch size 32,
the 25 training days, and validation days January 17 and March 23. Test evaluation
is disabled. Each task requests one L40S, 4 CPUs, 16 GB RAM and three hours.
The larger VLF models have not yet been timed on Kuma, so watch early epoch
timings against this limit. The trainer does not resume interrupted runs.

Outputs are `outputs/training/vlf-ARRAYID-TASK/`, including source/environment
provenance and data hashes. Logs are `slurm-acras-vlf-ARRAYID_TASK.out`.
Sync source/configs/tests and the four-feature dataset before submission. Keep
the code, dataset, and software fixed until all six tasks finish. Reproduction
requires matching hardware/software as well as the same seed and inputs; the
single-seed comparison does not estimate variation across initializations.

### Reproducible angular-feature comparison on Kuma

For the expanded CNN comparison plus peak-enriched summaries, use
`scripts/train_angles_variants_kuma.sbatch`. This is one array of 14 tasks:

| Tasks (unweighted / weighted) | Model config | Change |
| --- | --- | --- |
| 0 / 1 | `angular_cnn_gru` | Fresh average-pooling reference |
| 2 / 3 | `angular_cnn_temporal` | A: time kernel 5 |
| 4 / 5 | `angular_cnn_wide` | B: DOA kernel 7, elevation kernel 5 |
| 6 / 7 | `angular_cnn_max` | C: concatenate average and maximum pooling |
| 8 / 9 | `angular_cnn_temporal_max` | D: A plus C |
| 10 / 11 | `angular_cnn_deep` | E: third block, channels `[16,32,32]` / `[8,16,16]` |
| 12 / 13 | `summary_cnn_gru` | Summaries with peak position and dominance |

All tasks use the existing `angular_comparison` split/training preset at seed
42. The script fixes the task matrix so weighted and unweighted pairs differ
only by the loss weighting. Each task records its resolved model config and the
usual source, software and data provenance. Original model/checkpoint defaults
still use average pooling. Mean/max doubles the projection input width, while
each branch still outputs 16 features per second. Maximum pooling is computed
over angle only, within the same regions as average pooling.

```bash
sbatch --exclude=kl020 scripts/train_angles_variants_kuma.sbatch
```

The expanded script requests **three hours per task** to allow for wider and
deeper CNNs; this is a ceiling, not a runtime estimate. All tasks are eligible
to run concurrently, subject to Slurm availability and account limits. Logs
are `slurm-acras-angle-variants-ARRAYID_TASK.out`; outputs are
`outputs/training/angle-variants-ARRAYID-TASK/`. Reuse the existing three-feature
Parquet dataset. Sync `src/`, `scripts/`, `configs/` and `tests/` before submission,
and keep the source, packages and dataset fixed until the entire array finishes.
Run the focused tests including `tests/test_angular_variants.py` on Kuma first.
The local tests check seeded CPU repeatability; strict CUDA determinism must
also succeed on the cluster. A single seed is the initial screening stage.

`scripts/train_angles_kuma.sbatch` submits four tasks, all at learning rate
0.0003, seed 42, 20 epochs, batch size 32, weight decay 0.0001 and threshold
0.5. The `angular_comparison` preset reuses the 25 training dates and validation
dates 2026-01-17 / 2026-03-23 from `experiments/splits.yaml`. Test evaluation is
disabled. Array indices 0/1 select summaries without/with class weighting;
indices 2/3 select angular CNNs without/with weighting.

First create the three-feature Parquet dataset for all training and validation
days with `experiments=lf_angles`. Raw SONIC messages are required; LF-only
Parquet files cannot recover azimuth or elevation. Keep the label/window
settings identical to the baseline. In particular, obtain 2026-01-17 raw data
if it is absent locally. Sync the code and the resulting Parquet files to Kuma,
then run the focused model tests on Kuma before submitting production jobs.

```bash
sbatch --exclude=kl020 scripts/train_angles_kuma.sbatch
```

The two-hour limit applies to each task, not the entire array. An optional
`--array=0-3%1` runs the tasks sequentially. The exclusion avoids the node that
reported an ECC fault in the previous run; reconsider it after SCITAS repairs it.
Logs use `slurm-acras-angles-ARRAYID_TASK.out`; results use
`outputs/training/angles-ARRAYID-TASK/`.

Strict deterministic PyTorch algorithms are enabled; unavailable deterministic
kernels raise an error instead of silently using a nondeterministic path.
The batch environment configures cuBLAS and Python hash seeding before startup.
Every deterministic run writes `provenance.json` (source commit, hardware,
software and SHA256 of the used Parquet files), `source.tar.gz`, and
`requirements-frozen.txt` alongside its resolved config and usual outputs.
Hashing large daily files adds startup time. Archive and retain these files
with the results. Reproduction requires the same input files, source, package
versions, GPU type and execution settings; cross-platform bitwise identity is
not promised. One seed provides a repeatable comparison, not an estimate of
variation across random initializations.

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
| `threshold` | `null` | Explicit detection threshold; otherwise use the checkpoint |
| `threshold_source` | `checkpoint` | Use the checkpoint threshold or `validation_f1` |
| `radius_m` | `5000` | Distance threshold for tracked aircraft |
| `false_positive_radius_m` | `null` | Optional exclusion radius; `null` uses `radius_m` |
| `gap_seconds` | `[0,1,2]` | Causal score tolerances in seconds |
| `save_plots` | `true` | Save evaluation plots |
| `save_predictions` | `true` | Save one per-second prediction Parquet per completed day |
| `output_dir` | `outputs/replay_evaluation/<timestamp>` | Directory for results and configuration |

The script restores the exact model architecture, selected features and training
normalization from the checkpoint. It supports LF-only, LF/angular and both VLF
fusion models, without inference augmentation. No overlapping Parquet dataset
needs to be built: complete 30-second windows are assembled from raw SONIC data
at one-second intervals. A missing or invalid second in any selected feature
invalidates that window.

The script saves `results.json`, the resolved `config.yaml` and, when enabled,
figures and `predictions/<day>.parquet`. Prediction files contain station, window
start/end, raw score, six-second presence label, other-aircraft presence and the
boundary-exclusion flag. Each day's predictions are saved when that day finishes;
aggregate results and figures are saved after all days finish. All timestamps
are UTC. Labels cover the final six seconds, excluding the window end.

Select the threshold and tolerances on validation days before evaluating held-out
test days. `threshold_source=validation_f1` reads the saved
`validation_predictions.parquet` beside the checkpoint; it never tunes on replay
labels. This threshold was selected on non-overlapping validation windows, so its
optimality on one-second-stride windows is not assumed. `gap_seconds=[0,1,2]`
compares raw detections with a causal maximum over the current and preceding one
or two scores; it does not change the window stride.

For Kuma, upload the raw held-out day directories and their prepared aircraft
CSVs, in addition to the model run directory. Processed training windows alone
are insufficient. For example, from your Mac:

```bash
rsync -avP data/raw/validation/ \
  reiter@kuma.hpc.epfl.ch:~/ACRAS/data/raw/validation/
rsync -avP data/interim/scitas_aircraft_angles/ \
  reiter@kuma.hpc.epfl.ch:~/ACRAS/data/interim/scitas_aircraft_angles/
```

After syncing the code, submit from `~/ACRAS` on Kuma:

```bash
sbatch --exclude=kl020 scripts/evaluate_replay_kuma.sbatch \
  checkpoint=outputs/training/vlf-5339085-4/best.pt \
  'eval_days=[2026-01-18,2026-09-21]' \
  raw_dir=data/raw/validation \
  aircraft_dir=data/interim/scitas_aircraft_angles \
  threshold_source=validation_f1
```

Change `checkpoint` to select a baseline or another VLF model. The script requests
one GPU, 32 GB RAM and a four-hour limit, which can be overridden using
`sbatch --time=...`. Full-day replay includes dense aircraft interpolation as
well as inference; its runtime has not yet been benchmarked for these models.
Watch progress with `tail -f slurm-acras-replay-<JOBID>.out`. Outputs are written to
`outputs/replay_evaluation/kuma-<JOBID>/`. The script does not submit training jobs.

## Download ACRAS data

### Add first-of-month training days

The `train_first_of_month` preset selects November 2025 through October 2026,
without changing the existing validation or test dates. Run these from the
repository root on the machine with the raw data and your ACRAS API key:

```bash
PYTHONPATH=src .venv/bin/python scripts/download_acras_days.py \
  experiments=train_first_of_month output_dir=data/raw/train

PYTHONPATH=src .venv/bin/python scripts/prepare_aircraft_observations.py \
  experiments=train_first_of_month raw_dir=data/raw/train \
  output_dir=data/interim/scitas_aircraft

PYTHONPATH=src .venv/bin/python scripts/create_window_dataset.py \
  experiments=train_first_of_month raw_dir=data/raw/train \
  aircraft_dir=data/interim/scitas_aircraft \
  output_dir=data/processed/scitas_windows
```

The downloader prompts for the API key and resumes completed ten-minute chunks.
Wait for every selected day to finish before preprocessing it. The new Parquet
files are written into the existing
`30s_stride30s_J_5000m_label6s_complete` dataset variant. Add the 12 dates to
`train_dates` on a new training run; leave `val_dates` and `test_dates` separate.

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

Settings are in `configs/window_creation.yaml`. Override any setting using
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

To create aligned LF spectrogram, azimuth, and elevation windows in a separate
dataset directory, use the `lf_angles` preset with explicit dates and raw paths:

```bash
PYTHONPATH=src .venv/bin/python scripts/create_window_dataset.py \
  experiments=lf_angles 'dates=[2026-09-16]' \
  raw_dir=data/raw/train aircraft_dir=data/interim/scitas_aircraft
```

The resulting files contain `lf_spectrogram`, `lf_azimuth`, and
`lf_elevation`, with time first in each array. The configurable
`SonicFeatureDataset` returns a tensor when one feature is selected or a mapping
when several are selected. For future multimodal models, set
`training.dataset_class=acras.data.sonic_feature_dataset.SonicFeatureDataset` and
`training.dataset_features=[lf_spectrogram,lf_azimuth,lf_elevation]`.
Normalization is fitted separately for each selected modality on training
data. VLF fields are not included. Current model configs still select LF-only
inputs.

For a model that consumes the azimuth input, use
`augmentation=random_azimuth_shift` during training. This Hydra option rolls
each 180-bin azimuth profile by one random offset per window, shared by all
time steps. It applies only to training samples; validation and test data are
unchanged. The default probability is 1.0; override it with
`training.train_transform.probability=0.5` if desired. The transform uses the
training seed, and the original Parquet files are not modified.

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
