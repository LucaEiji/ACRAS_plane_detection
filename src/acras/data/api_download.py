"""Download ACRAS days as resumable ten-minute JSONL chunks."""

import json
from collections.abc import Sequence
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from websockets.sync.client import connect

from acras.constants import (
    ACRAS_CHANNELS,
    ACRAS_SERVER_URL,
    ACRAS_STATION_IDS,
    ACRAS_TIMEZONE,
    ACRAS_ZONE_ID,
)
from acras.paths import DATA_DIR


def _utc_string(value):
    """Format a datetime as a UTC string ending in Z."""
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _day_windows(day):
    """Yield ten-minute UTC intervals covering a local calendar day."""
    zone = ZoneInfo(ACRAS_TIMEZONE)
    start = datetime.combine(day, time.min, zone).astimezone(UTC)
    end = datetime.combine(day + timedelta(days=1), time.min, zone).astimezone(UTC)
    while start < end:
        stop = min(start + timedelta(minutes=10), end)
        yield start, stop
        start = stop


def _prepare_manifest(output, settings):
    """Prevent resuming a folder with different download settings."""
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != settings:
            raise ValueError(f"Different settings in {output}. Use another folder.")
    elif any(output.iterdir()):
        raise ValueError(f"Nonempty directory has no manifest: {output}")
    else:
        manifest.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")


def _replay(ws, request, destination):
    """Keep the file partial until the replay finishes successfully."""
    partial = destination.with_suffix(".jsonl.partial")
    ws.send(json.dumps(request))
    started = False
    with partial.open("w", encoding="utf-8") as file:
        while True:
            message = ws.recv(timeout=180)
            if not isinstance(message, str):
                raise RuntimeError("Unexpected binary message.")
            record = json.loads(message)
            kind = record.get("kind")
            if kind == "ERROR":
                raise RuntimeError(f"API error: {record.get('code')}: {record.get('message')}")
            if record.get("requestId") != request["requestId"]:
                continue
            if kind == "REPLAY_CANCELLED":
                raise RuntimeError("Replay cancelled. Rerun to resume.")
            if kind == "REPLAY_START":
                stations = sorted(s["id"] for s in record.get("stations", []))
                if stations != request["stations"]:
                    raise RuntimeError(f"Unexpected station selection: {stations}")
                started = True
            file.write(message + "\n")
            if kind == "REPLAY_END":
                if not started:
                    raise RuntimeError("Replay ended without starting.")
                break
    partial.replace(destination)


def _download_day(day, api_key, selection, output):
    """Download missing chunks for one day and return their count."""
    windows = list(_day_windows(day))
    _prepare_manifest(output, {
        **selection,
        "url": ACRAS_SERVER_URL,
        "date": str(day),
        "timezone": ACRAS_TIMEZONE,
        "from": _utc_string(windows[0][0]),
        "to": _utc_string(windows[-1][1]),
    })

    pending = []
    for index, (start, end) in enumerate(windows, 1):
        path = output / f"chunk_{index:03d}.jsonl"
        if not path.exists():
            pending.append((index, start, end, path))
    print(f"{day}: {len(pending)}/{len(windows)} chunks remaining", flush=True)
    if not pending:
        return 0

    with connect(
        ACRAS_SERVER_URL,
        additional_headers={"X-Api-Key": api_key},
        max_size=64 * 1024 * 1024,
        open_timeout=30,
    ) as ws:
        welcome = json.loads(ws.recv(timeout=60))
        if welcome.get("kind") != "WELCOME" or welcome.get("proto") != 1:
            raise RuntimeError("Expected WELCOME with protocol version 1.")
        for index, start, end, path in pending:
            request = {
                **selection,
                "kind": "REPLAY",
                "requestId": index,
                "from": _utc_string(start),
                "to": _utc_string(end),
            }
            _replay(ws, request, path)
            print(f"[{day} {index}/{len(windows)}] Saved {path.name}", flush=True)
    return len(pending)


def download_acras_mutli_days(
    dates: Sequence[date],
    api_key: str,
    station_ids: Sequence[int] = ACRAS_STATION_IDS,
    channels: Sequence[str] = ACRAS_CHANNELS,
    output_dir: Path = DATA_DIR / "raw",
    output: Path | None = None,
) -> int:
    """Download unique days; return the number of new chunks.

    Use output_dir for daily folders, or output for one exact single-day folder.
    """
    days = sorted(set(dates))
    api_key = api_key.strip()
    requested = {channel.upper() for channel in channels}
    unknown = requested - set(ACRAS_CHANNELS)
    if not days or not station_ids or not requested:
        raise ValueError("Provide at least one date, station ID, and channel.")
    if not api_key:
        raise ValueError("An ACRAS API key is required.")
    if output is not None and len(days) > 1:
        raise ValueError("Use output_dir for multiple days.")
    if unknown:
        raise ValueError(f"Unknown channels: {sorted(unknown)}")

    selected = [channel for channel in ACRAS_CHANNELS if channel in requested]
    suffix = "" if selected == list(ACRAS_CHANNELS) else "_" + "_".join(selected).lower()
    selection = {
        "zoneId": ACRAS_ZONE_ID,
        "stations": sorted(set(station_ids)),
        "channels": selected,
        "flightMode": "SNAPSHOT",
    }
    count = 0
    for day in days:
        destination = output or output_dir / f"acras_{day}{suffix}"
        count += _download_day(day, api_key, selection, destination)
    return count
