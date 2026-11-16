# Configurations

Store version-controlled YAML configuration for data processing, training,
evaluation, and experiments here. Keep secrets and machine-specific paths in
`.env`, not in committed configuration files.

`prepare_data.yaml` configures `scripts/prepare_aircraft_observations.py`.
Supply `date=YYYY-MM-DD`; the input and interim output paths derive from that
date. Override them with `raw_dir=...` and `output_file=...` if needed.
See `scripts/README.md` for commands.
