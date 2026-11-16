# Data

Use the following directories for datasets:

- `raw/`: Original, immutable source data.
- `interim/`: Intermediate files created during preparation.
- `processed/`: Model-ready datasets.

Data files are intentionally ignored by Git. Record dataset sources, versions,
licenses, and preprocessing decisions in this directory as the project grows.

## Aircraft types

Aircraft-type information comes from the
[Mictronics/readsb database](https://raw.githubusercontent.com/Mictronics/readsb-protobuf/dev/webapp/src/db/types.json),
saved as `reference/aircraft_types.json`.

Each entry contains the aircraft name, description code, and wake category:

```json
"A320": ["AIRBUS A-320", "L2J", "M"]
```

Match observations using `icaoTypeCode`. The last character of the description
identifies the engine type: `J` = jet, `P` = piston, `T` = turboprop/turboshaft,
`E` = electric, and `R` = rocket. This file also includes `M` for a special
motorglider entry and `-` for unspecified or not applicable.

For example, `L2J` means a landplane with two jet engines. The separate `M`
is its wake category, not its engine type.

```python
engine_type = aircraft_types["A320"][1][-1]  # "J"
```

Keep missing or unmatched types as unknown.
