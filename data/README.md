# Data

- `raw/acras_<date>/`: Downloaded JSONL chunks and replay manifest.
- `raw/aircraft_types.json`: Required aircraft-type lookup from
  [Mictronics/readsb](https://raw.githubusercontent.com/Mictronics/readsb-protobuf/dev/webapp/src/db/types.json).
- `interim/aircraft_observations/<date>.csv`: Prepared aircraft observations.
- `processed/window_datasets/<variant>/<date>.parquet`: Labeled acoustic windows.

Data files are ignored by Git. Keep raw files unchanged. Unmatched aircraft
types are stored with engine code `-`.

See [scripts/README.md](../scripts/README.md) to prepare the data.
