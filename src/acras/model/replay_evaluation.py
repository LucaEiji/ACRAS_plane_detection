"""Replay recorded days and evaluate model predictions."""

from bisect import bisect_right
from collections import Counter, deque
from collections.abc import Iterable, Iterator, Sequence
from datetime import date, datetime, timedelta
from functools import lru_cache, partial
from math import isfinite
from pathlib import Path
from typing import Any, cast

import polars as pl
import torch
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader

from acras.data.inference_dataset import InferenceDataset
from acras.data.loader import load_aircraft_observations, load_raw_sonic_observations
from acras.training import move_inputs_to_device

SECOND = timedelta(seconds=1)
TRACKED = "tracked_aircraft_within_radius"
OTHER = "other_aircraft_within_radius"


def get_aircraft_interpolated(
    aircraft_observations: pl.DataFrame, time: datetime, station_id: int
) -> list[dict[str, Any]]:
    """Estimate each aircraft's distance from the station at the given time."""
    if time.utcoffset() is None:
        raise ValueError("time must include a timezone")

    t = pl.col("snapshot_time")
    margin = timedelta(seconds=6)
    snapshots = aircraft_observations.filter(
        t.is_between(time - margin, time + margin)
    ).sort("snapshot_time")

    columns = ["snapshot_time", f"distance_to_{station_id}_m", "engine_type"]
    aircraft = []

    for (icao24,), track in snapshots.group_by("icao24"):
        before = track.filter(t <= time)
        after = track.filter(t >= time)

        if icao24 is None or before.is_empty() or after.is_empty():
            continue

        t0, d0, engine0 = before.select(columns).row(-1)
        t1, d1, engine1 = after.select(columns).row(0)
        if d0 is None or d1 is None:
            continue

        fraction = (time - t0) / (t1 - t0) if t0 != t1 else 0
        aircraft.append(
            {
                "icao24": icao24,
                "station_id": station_id,
                "time": time,
                "engine_type": engine0 if engine0 == engine1 else "-",
                "distance_m": d0 + fraction * (d1 - d0),
            }
        )

    return aircraft


def get_label(
    aircraft_observations: pl.DataFrame,
    time: datetime,
    station_id: int,
    engines_to_track: Iterable[str],
    radius_m: float = 5000,
) -> tuple[dict[str, bool], list[dict[str, Any]]]:
    """Return the two presence flags and all interpolated aircraft."""
    aircraft = get_aircraft_interpolated(aircraft_observations, time, station_id)
    engines = {a["engine_type"] for a in aircraft if a["distance_m"] <= radius_m}
    tracked = set(engines_to_track)

    return {
        TRACKED: bool(engines & tracked),
        OTHER: bool(engines - tracked),
    }, aircraft


def _iter_predictions(
    model: torch.nn.Module, loader: DataLoader, device: str | torch.device
) -> Iterator[dict[str, Any]]:
    """Run inference in batches and yield one prediction per window."""
    model.eval()

    for windows, station_ids, window_ends in loader:
        with torch.inference_mode():
            logits = model(move_inputs_to_device(windows, device))
            scores = logits.sigmoid().reshape(-1).cpu().tolist()

        for station, time, score in zip(station_ids, window_ends, scores):
            yield {"station_id": int(station), "time": time, "score": score}


def get_predictions(
    model: torch.nn.Module, loader: DataLoader, device: str | torch.device
) -> list[dict[str, Any]]:
    """Collect predictions into a list for inspection."""
    return list(_iter_predictions(model, loader, device))


def _summarize(
    counts: Counter[tuple[bool, bool, bool]],
) -> dict[str, int | float | None]:
    """Compute confusion counts and scores from per-second presence counts."""
    # The four confusion-matrix cells, in order: TN, FP, FN, TP.
    actual = [False, False, True, True]
    predicted = [False, True, False, True]
    weights = [
        counts[a, p, False] + counts[a, p, True] for a, p in zip(actual, predicted)
    ]
    tn, fp, fn, tp = weights

    precision = recall = f1 = None
    if tp or fp or fn:
        precision_value, recall_value, f1_value, _ = precision_recall_fscore_support(
            actual,
            predicted,
            sample_weight=weights,
            average="binary",
            zero_division=0,
        )
        # With binary averaging, sklearn returns scalar values, not arrays.
        precision = float(cast(float, precision_value))
        recall = float(cast(float, recall_value))
        f1 = float(cast(float, f1_value))

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "fp_with_other_aircraft": counts[False, True, True],
        "tn_with_other_aircraft": counts[False, False, True],
        "precision": precision if tp + fp else None,
        "recall": recall if tp + fn else None,
        "f1": f1,
    }


def evaluate(
    model: torch.nn.Module,
    eval_days: Sequence[str | date],
    device: str | torch.device,
    engines_to_track: Iterable[str],
    *,
    mean: float = 0.0,
    std: float = 1.0,
    features: Sequence[str] = ("lf_spectrogram",),
    normalization=None,
    predictions_dir: str | Path | None = None,
    raw_dir: str | Path = "data/raw",
    aircraft_dir: str | Path = "data/interim/aircraft_observations",
    raw_suffix: str = "",
    batch_size: int = 32,
    window_seconds: int = 30,
    threshold: float = 0.5,
    radius_m: float = 5000,
    false_positive_radius_m: float | None = None,
    gap_seconds: Sequence[int] = (0, 1, 2),
) -> dict[str, Any]:
    """Stream day windows and return per-second metrics and observed flybys.

    Use checkpoint normalization for each selected feature, without augmentation.
    If predictions_dir is set, save one score/label Parquet per completed day.
    Per-second labels describe
    aircraft presence during the six seconds before each window end, excluding
    the end itself. Flybys use instantaneous positions at the window end;
    missing acoustic or aircraft data can split them.
    If false_positive_radius_m exceeds radius_m, seconds with a tracked
    aircraft in that boundary zone and none within radius_m during the six
    seconds are excluded from confusion counts, regardless of prediction. It defaults to
    radius_m, so no boundary seconds are excluded. The result reports their
    count as excluded_boundary_seconds; flybys still use radius_m.
    The per_station section provides the same counts and tolerance metrics
    separately for each station.
    Engine-type counts record FP and TN seconds with each distinct nearby
    non-tracked engine type, overall and per station for each tolerance.
    Distance histograms count confusion outcomes by the closest known tracked
    aircraft in the six-second interval, with unavailable distances separate.
    """
    days = sorted(str(day) for day in eval_days)
    gaps = tuple(dict.fromkeys(gap_seconds))
    tracked_engines = set(engines_to_track)

    if not days or len(days) != len(set(days)):
        raise ValueError("Provide at least one evaluation day, without duplicates")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    if radius_m <= 0 or batch_size <= 0:
        raise ValueError("radius_m and batch_size must be positive")
    if false_positive_radius_m is None:
        false_positive_radius_m = radius_m
    if not false_positive_radius_m >= radius_m:
        raise ValueError("false_positive_radius_m must be at least radius_m")
    if any(not isinstance(gap, int) or gap < 0 for gap in gaps):
        raise ValueError("gap_seconds must contain non-negative integers")

    # Gap 0 always gives us the raw metrics.
    counts = {gap: Counter() for gap in (0, *gaps)}
    distance_edges = sorted(
        {
            0,
            1000,
            2000,
            3000,
            4000,
            5000,
            5500,
            6000,
            8000,
            10000,
            15000,
            20000,
            50000,
            100000,
            radius_m,
            false_positive_radius_m,
        }
    )
    outcomes = ("tp", "fp", "tn", "fn")
    distance_counts = {
        gap: {
            "counts": {outcome: [0] * len(distance_edges) for outcome in outcomes},
            "unavailable": dict.fromkeys(outcomes, 0),
        }
        for gap in counts
    }
    engine_counts = {gap: {"fp": Counter(), "tn": Counter()} for gap in counts}
    station_counts = {}
    station_engine_counts = {}
    station_windows = Counter()
    station_excluded = Counter()
    history_size = max(counts) + 1
    histories = {}
    previous_time = {}
    active_flybys = {}
    flybys = []
    total_windows = 0
    excluded_boundary_seconds = 0

    if predictions_dir is not None:
        predictions_dir = Path(predictions_dir)
        predictions_dir.mkdir(parents=True, exist_ok=False)
    model.to(device)
    for day in days:
        observations = load_aircraft_observations(Path(aircraft_dir) / f"{day}.csv")
        sonic = load_raw_sonic_observations(
            Path(raw_dir) / f"acras_{day}{raw_suffix}", features
        )
        dataset = InferenceDataset(
            sonic,
            mean=mean,
            std=std,
            window_seconds=window_seconds,
            features=features,
            normalization=normalization,
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        reference = lru_cache(maxsize=32)(
            partial(
                get_label,
                observations,
                engines_to_track=tracked_engines,
                radius_m=radius_m,
            )
        )

        day_predictions = []
        for prediction in _iter_predictions(model, loader, device):
            station = prediction["station_id"]
            time = datetime.fromisoformat(prediction["time"])
            total_windows += 1
            station_windows[station] += 1
            if station not in station_counts:
                station_counts[station] = {gap: Counter() for gap in counts}
                station_engine_counts[station] = {
                    gap: {"fp": Counter(), "tn": Counter()} for gap in counts
                }

            # A missing second breaks both the score history and any ongoing flybys.
            if previous_time.get(station) != time - SECOND:
                histories[station] = deque(maxlen=history_size)
                active_flybys[station] = {}
            previous_time[station] = time

            # The model's label covers the six seconds before the window end.
            interval = [reference(time - i * SECOND, station) for i in range(1, 7)]
            label = {
                TRACKED: any(flags[TRACKED] for flags, _ in interval),
                OTHER: any(flags[OTHER] for flags, _ in interval),
            }
            interval_aircraft = [plane for _, planes in interval for plane in planes]
            closest_distance = min(
                (
                    plane["distance_m"]
                    for plane in interval_aircraft
                    if plane["engine_type"] in tracked_engines
                    and plane["distance_m"] is not None
                    and isfinite(plane["distance_m"])
                    and plane["distance_m"] >= 0
                ),
                default=None,
            )
            # Flyby intervals continue to use positions at the window end.
            _, aircraft = reference(time, station)
            tracked_ids = {
                a["icao24"]
                for a in aircraft
                if a["distance_m"] <= radius_m and a["engine_type"] in tracked_engines
            }
            boundary = not label[TRACKED] and any(
                a["engine_type"] in tracked_engines
                and radius_m < a["distance_m"] <= false_positive_radius_m
                for a in interval_aircraft
            )
            excluded_boundary_seconds += int(boundary)
            station_excluded[station] += int(boundary)
            if predictions_dir is not None:
                day_predictions.append(
                    {
                        "day": day,
                        "station_id": station,
                        "window_start": time - timedelta(seconds=window_seconds),
                        "window_end": time,
                        "score": prediction["score"],
                        "label": int(label[TRACKED]),
                        "other_aircraft": label[OTHER],
                        "excluded_boundary": boundary,
                    }
                )
            other_engines = {
                a["engine_type"] or "-"
                for a in interval_aircraft
                if a["distance_m"] <= radius_m
                and a["engine_type"] not in tracked_engines
            }

            # Gap 2 looks at the current score and the two preceding scores.
            histories[station].append(prediction["score"])
            scores = list(histories[station])
            detected = {}
            for gap in counts:
                detected[gap] = max(scores[-(gap + 1) :]) >= threshold
                if not boundary:
                    outcome = (
                        ("tp" if detected[gap] else "fn")
                        if label[TRACKED]
                        else ("fp" if detected[gap] else "tn")
                    )
                    if closest_distance is None:
                        distance_counts[gap]["unavailable"][outcome] += 1
                    else:
                        index = bisect_right(distance_edges, closest_distance) - 1
                        distance_counts[gap]["counts"][outcome][index] += 1
                    counts[gap][label[TRACKED], detected[gap], label[OTHER]] += 1
                    station_counts[station][gap][
                        label[TRACKED], detected[gap], label[OTHER]
                    ] += 1
                    if not label[TRACKED]:
                        outcome = "fp" if detected[gap] else "tn"
                        engine_counts[gap][outcome].update(other_engines)
                        station_engine_counts[station][gap][outcome].update(
                            other_engines
                        )

            # Extend ongoing flybys and start one for each newly observed aircraft.
            active = active_flybys[station]
            for icao24 in active.keys() - tracked_ids:
                del active[icao24]

            for icao24 in tracked_ids:
                if icao24 not in active:
                    flyby = {
                        "icao24": icao24,
                        "station_id": station,
                        "start": time,
                        "end": time,
                        "valid_seconds": 0,
                        "detected_seconds": dict.fromkeys(gaps, 0),
                    }
                    active[icao24] = flyby
                    flybys.append(flyby)

                flyby = active[icao24]
                flyby["end"] = time
                flyby["valid_seconds"] += 1
                for gap in gaps:
                    flyby["detected_seconds"][gap] += detected[gap]

        if predictions_dir is not None:
            pl.DataFrame(
                day_predictions,
                schema={
                    "day": pl.String,
                    "station_id": pl.Int64,
                    "window_start": pl.Datetime("us", "UTC"),
                    "window_end": pl.Datetime("us", "UTC"),
                    "score": pl.Float64,
                    "label": pl.Int64,
                    "other_aircraft": pl.Boolean,
                    "excluded_boundary": pl.Boolean,
                },
            ).write_parquet(predictions_dir / f"{day}.parquet")
        print(
            f"{day}: evaluated {len(dataset):,} one-second-stride windows", flush=True
        )

    for flyby in flybys:
        seconds = flyby.pop("detected_seconds")
        flyby["detected_proportion"] = {
            gap: count / flyby["valid_seconds"] for gap, count in seconds.items()
        }

    return {
        "total_windows": total_windows,
        "excluded_boundary_seconds": excluded_boundary_seconds,
        "metrics": _summarize(counts[0]),
        "tolerance_metrics": {gap: _summarize(counts[gap]) for gap in gaps},
        "engine_type_counts": engine_counts,
        "distance_histograms": {
            "bin_edges_m": distance_edges,
            "radius_m": radius_m,
            "false_positive_radius_m": false_positive_radius_m,
            "by_tolerance": distance_counts,
        },
        "per_station": {
            station: {
                "total_windows": station_windows[station],
                "excluded_boundary_seconds": station_excluded[station],
                "metrics": _summarize(by_gap[0]),
                "tolerance_metrics": {gap: _summarize(by_gap[gap]) for gap in gaps},
                "engine_type_counts": station_engine_counts[station],
            }
            for station, by_gap in sorted(station_counts.items())
        },
        "flybys": flybys,
    }
