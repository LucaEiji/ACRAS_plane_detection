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
T
**Note** The API accepts at most 600 seconds (10 minutes) per replay request without
raw audio, so a standard 24-hour day is downloaded as 144 JSONL chunks.
