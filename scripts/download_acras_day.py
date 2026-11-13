"""Download a local calendar day as resumable 10-minute JSONL replay chunks.

Keeps selected channel messages, including initial states.
Does not request raw waveforms or subscribe to live data.
"""

import argparse
import getpass
import json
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


def utc_string(value):
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def day_windows(day):
    zone = ZoneInfo(ACRAS_TIMEZONE)
    start = datetime.combine(day, time.min, zone).astimezone(UTC)
    end = datetime.combine(day + timedelta(days=1), time.min, zone).astimezone(UTC)
    while start < end:
        stop = min(start + timedelta(minutes=10), end)
        yield start, stop
        start = stop


def replay(ws, request, destination):
    """Publish a chunk only after a valid, complete replay has been received."""
    partial = destination.with_suffix(".jsonl.partial")
    ws.send(json.dumps(request))
    started = False
    with partial.open("w", encoding="utf-8") as handle:
        while True:
            message = ws.recv(timeout=180)
            if not isinstance(message, str):
                raise RuntimeError("Unexpected binary data; RAW was not requested.")
            record = json.loads(message)
            kind = record.get("kind")
            if kind == "ERROR":
                raise RuntimeError(
                    f"API error: {record.get('code')}: {record.get('message')}"
                )
            if record.get("requestId") != request["requestId"]:
                continue
            if kind == "REPLAY_CANCELLED":
                raise RuntimeError("Replay cancelled. Rerun to resume this window.")
            if kind == "REPLAY_START":
                stations = sorted(s["id"] for s in record.get("stations", []))
                if stations != request["stations"]:
                    raise RuntimeError(
                        f"Requested stations not all selected: {stations}"
                    )
                started = True
            handle.write(message + "\n")
            if kind == "REPLAY_END":
                if not started:
                    raise RuntimeError("REPLAY_END received without REPLAY_START.")
                break
    partial.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--date", required=True, type=date.fromisoformat, help="YYYY-MM-DD"
    )
    parser.add_argument("--stations", type=int, nargs="+", default=ACRAS_STATION_IDS)
    parser.add_argument(
        "--channels",
        nargs="+",
        type=str.upper,
        choices=ACRAS_CHANNELS,
        default=ACRAS_CHANNELS,
        help="Channels to download (default: all three)",
    )
    parser.add_argument("--output", type=Path, help="Output directory")
    args = parser.parse_args()

    windows = list(day_windows(args.date))
    channels = [channel for channel in ACRAS_CHANNELS if channel in args.channels]
    suffix = (
        "" if channels == list(ACRAS_CHANNELS) else "_" + "_".join(channels).lower()
    )
    output = args.output or DATA_DIR / "raw" / f"acras_{args.date}{suffix}"
    output.mkdir(parents=True, exist_ok=True)

    selection = {
        "zoneId": ACRAS_ZONE_ID,
        "stations": sorted(set(args.stations)),
        "channels": channels,
        "flightMode": "SNAPSHOT",
    }
    settings = {
        **selection,
        "url": ACRAS_SERVER_URL,
        "date": str(args.date),
        "timezone": ACRAS_TIMEZONE,
        "from": utc_string(windows[0][0]),
        "to": utc_string(windows[-1][1]),
    }

    manifest = output / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != settings:
            parser.error(
                "Selection differs from the manifest. Choose another --output."
            )
    else:
        if any(output.iterdir()):
            parser.error("Nonempty directory has no manifest. Choose another --output.")
        manifest.write_text(json.dumps(settings, indent=2) + "\n")

    pending = [
        (i, start, end)
        for i, (start, end) in enumerate(windows, 1)
        if not (output / f"chunk_{i:03d}.jsonl").exists()
    ]
    if not pending:
        print(f"All {len(windows)} windows already downloaded: {output}")
        return

    api_key = getpass.getpass("Paste your ACRAS API key (hidden): ").strip()
    if not api_key:
        parser.error("An ACRAS API key is required.")
    print(f"{len(pending)} windows remaining; timezone: {ACRAS_TIMEZONE}", flush=True)
    # One persistent connection; no SUBSCRIBE, so no live messages are requested.
    with connect(
        ACRAS_SERVER_URL,
        additional_headers={"X-Api-Key": api_key},
        max_size=64 * 1024 * 1024,
        open_timeout=30,
    ) as ws:
        welcome = json.loads(ws.recv(timeout=60))
        if welcome.get("kind") != "WELCOME" or welcome.get("proto") != 1:
            raise RuntimeError("Expected WELCOME with protocol version 1.")
        for index, start, end in pending:
            request = {
                **selection,
                "kind": "REPLAY",
                "requestId": index,
                "from": utc_string(start),
                "to": utc_string(end),
            }
            replay(ws, request, output / f"chunk_{index:03d}.jsonl")
            print(
                f"[{index}/{len(windows)}] Saved "
                f"{utc_string(start)} — {utc_string(end)}",
                flush=True,
            )
    print(f"Download complete: {output}")


if __name__ == "__main__":
    main()
