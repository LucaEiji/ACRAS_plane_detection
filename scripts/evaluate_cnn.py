"""Plot CNN training history and optionally evaluate its validation partition."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
import polars as pl
import torch
from plot_scitas_cnn import (
    plot_confusion_matrix,
    plot_history,
    plot_hourly_errors,
    plot_precision_recall,
    plot_shared_errors,
    plot_threshold_scores,
)
from torch.utils.data import DataLoader
from train_cnn import resolve_device

from acras.data.cnn_windows import (
    WindowDataset,
    load_scitas_day,
    load_splits,
)
from acras.models.cnn import build_model
from acras.models.cnn_metrics import (
    REPORT_THRESHOLDS,
    classification_metrics,
    error_overlap,
    error_rates_by,
    probability_metrics,
    threshold_metrics,
)
from acras.paths import PROJECT_ROOT


def evaluate_predictions(labels, probabilities, output_dir):
    """Export aggregate metrics only; never export individual predictions."""
    result = probability_metrics(labels, probabilities)
    comparison = result["threshold_comparison"]
    csv_path = output_dir / "threshold_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)
    plot_precision_recall(
        labels, probabilities, result["average_precision"], output_dir
    )
    plot_threshold_scores(result["threshold_curve"], output_dir)
    plot_confusion_matrix(result["confusion_matrix"], output_dir)
    (output_dir / "validation_metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )
    return result


def validation_predictions(checkpoint, device):
    """Rebuild the validation partition from the checkpoint configuration."""
    cfg = checkpoint["config"]
    if cfg.get("smoke_test", False):
        raise ValueError("Smoke checkpoints are not for full validation evaluation")

    train, validation, _ = load_splits(cfg)
    stats = checkpoint["normalization"]
    dataset = WindowDataset(validation, stats["mean"], stats["std"], train[0][0].shape)
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=False)
    model = build_model(
        cfg.get("model", "v1"), tuple(cfg["channels"]), cfg["dropout"]
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    labels, probabilities = [], []
    with torch.inference_mode():
        for spectra, batch_labels in loader:
            probabilities.extend(
                torch.sigmoid(model(spectra.to(device))).cpu().tolist()
            )
            labels.extend(batch_labels.tolist())
    return labels, probabilities


SCITAS_DATES = ("2026-03-23", "2026-09-21")
SCITAS_ZONE = "Europe/Zurich"
SCITAS_TOTALS = (11489, 2471)


def load_scitas_runs(roots, device):
    runs = {}
    for days, root in zip((3, 12), roots, strict=True):
        for version in ("v1", "v2"):
            folder = root / version
            history = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
            best = min(history["history"], key=lambda row: row["validation"]["loss"])
            checkpoint = torch.load(
                folder / "best.pt", map_location="cpu", weights_only=True
            )
            cfg = checkpoint["config"]
            validation_paths = [Path(p) for p in cfg["validation_files"]]
            if (
                cfg["mode"] != "multi_day"
                or cfg.get("smoke_test", False)
                or cfg.get("model", "v1") != version
                or history["model"] != version
                or len(cfg["train_files"]) != days
                or cfg["timezone"] != SCITAS_ZONE
                or cfg["feature"] != "lf_spectrogram"
                or sorted(p.name for p in validation_paths)
                != [f"{day}.parquet" for day in SCITAS_DATES]
                or len({p.parent for p in validation_paths}) != 1
                or {Path(p).stem for p in cfg["train_files"]} & set(SCITAS_DATES)
                or checkpoint["epoch"] != history["best_epoch"]
                or checkpoint["epoch"] != best["epoch"]
                or not np.isclose(
                    checkpoint["validation_loss"], best["validation"]["loss"]
                )
            ):
                raise ValueError(f"Checkpoint and run configuration mismatch: {folder}")
            norm = checkpoint["normalization"]
            if not np.isfinite([norm["mean"], norm["std"]]).all() or norm["std"] <= 0:
                raise ValueError(f"Invalid saved normalization: {folder}")
            model = build_model(version, tuple(cfg["channels"]), cfg["dropout"])
            model.load_state_dict(checkpoint["model_state_dict"])
            runs[f"{version}_{days}d"] = (model.to(device).eval(), norm, cfg, best)
    return runs


def scitas_window_scores(runs, validation_dir, device):
    """Score all models in the same row order and retain a stable station/time key."""
    days = []
    for day in SCITAS_DATES:
        path = validation_dir / f"{day}.parquet"
        rows, metadata = load_scitas_day(path, day, SCITAS_ZONE)
        for name, (model, norm, cfg, _) in runs.items():
            dataset = WindowDataset(rows, norm["mean"], norm["std"], (30, 801))
            loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=False)
            with torch.inference_mode():
                logits = torch.cat([model(x.to(device)).cpu() for x, _ in loader])
            del loader, dataset
            if logits.shape != (len(rows),) or not torch.isfinite(logits).all():
                raise ValueError(f"Invalid predictions: {name}, {day}")
            metadata = metadata.with_columns(
                pl.Series(f"p_{name}", logits.sigmoid().numpy()),
                pl.Series(f"logit_{name}", logits.numpy()),
            )
        days.append(metadata)
        del rows
    frame = pl.concat(days).sort("local_start", "station_id")
    if (frame.height, frame["label"].sum()) != SCITAS_TOTALS:
        raise ValueError("Validation window/positive counts differ from SCITAS history")
    return frame


def write_error_summary(frame, names, output):
    marked, pairs, changes, counts_by_kind = error_overlap(frame, names)
    pl.DataFrame(
        pairs,
        schema=["day", "error", "model_a", "model_b", "both", "either", "jaccard"],
        orient="row",
    ).write_csv(output / "overlap.csv")
    pl.DataFrame(
        changes,
        schema=[
            "error",
            "3_day",
            "12_day",
            "both_wrong",
            "corrected",
            "introduced",
            "both_correct",
        ],
        orient="row",
    ).write_csv(output / "paired_changes.csv")
    plot_shared_errors(counts_by_kind, output)
    counts = [
        (kind, i, int(count))
        for kind, values in counts_by_kind.items()
        for i, count in enumerate(values)
    ]
    pl.DataFrame(
        counts, schema=["error", "models_wrong", "windows"], orient="row"
    ).write_csv(output / "shared_errors.csv")
    return marked


def write_error_strata(frame, names, output):
    for keys in (("station_id",), ("day",), ("hour",), ("day", "station_id", "hour")):
        table = error_rates_by(frame, names, keys)
        table.write_csv(output / f"errors_by_{'_'.join(keys)}.csv")
        if len(keys) == 3:
            plot_hourly_errors(table, names, output)


def compare_scitas_windows(roots, validation_dir, output, device):
    runs = load_scitas_runs(roots, device)
    frame = scitas_window_scores(runs, validation_dir, device)
    check, sweep = {}, []
    for name, (_, _, _, best) in runs.items():
        expected = best["validation"]["confusion_matrix"]
        actual = classification_metrics(frame["label"], frame[f"logit_{name}"])
        check[name] = {
            "epoch": best["epoch"],
            "expected_matrix": expected,
            "observed": actual,
        }
        if expected != actual["confusion_matrix"]:
            print(f"WARNING: {name} confusion matrix differs from the saved history.")
        for threshold in REPORT_THRESHOLDS:
            row = threshold_metrics(
                frame["label"],
                frame[f"p_{name}"],
                threshold,
                logits=frame[f"logit_{name}"],
            )
            sweep.append(dict(model=name, **row))
    output.mkdir(parents=True, exist_ok=False)
    (output / "reproduction.json").write_text(
        json.dumps(check, indent=2), encoding="utf-8"
    )
    pl.DataFrame(sweep).write_csv(output / "threshold_comparison.csv")
    names = list(runs)
    frame = write_error_summary(frame, names, output)
    frame.filter(pl.col("models_wrong") > 0).write_csv(output / "error_windows.csv")
    write_error_strata(frame, names, output)


def main():
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    default_root = PROJECT_ROOT / "outputs/cnn"
    parser.add_argument("--metrics", type=Path, default=default_root / "metrics.json")
    parser.add_argument("--checkpoint", type=Path, default=default_root / "best.pt")
    parser.add_argument("--output-dir", type=Path, default=default_root / "evaluation")
    parser.add_argument(
        "--inference",
        action="store_true",
        help="Evaluate the saved validation partition",
    )
    parser.add_argument(
        "--device", default="cpu", help="PyTorch inference device (default: cpu)"
    )
    parser.add_argument(
        "--compare-scitas", nargs=2, type=Path, metavar=("3D_ROOT", "12D_ROOT")
    )
    parser.add_argument("--validation-dir", type=Path, help="Original validation data")
    args = parser.parse_args()
    if args.compare_scitas:
        if (
            args.inference
            or not args.validation_dir
            or args.output_dir == default_root / "evaluation"
        ):
            parser.error("SCITAS mode needs --validation-dir and a new --output-dir")
        if args.output_dir.exists():
            parser.error("SCITAS comparison requires a new output directory")
        compare_scitas_windows(
            args.compare_scitas,
            args.validation_dir,
            args.output_dir,
            resolve_device(args.device),
        )
        print(f"SCITAS comparison saved to {args.output_dir}")
        return
    device = resolve_device(args.device) if args.inference else None
    history = json.loads(args.metrics.read_text(encoding="utf-8"))["history"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_history(history, args.output_dir)
    if args.inference:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        labels, probabilities = validation_predictions(checkpoint, device)
        evaluate_predictions(labels, probabilities, args.output_dir)
    print(f"Evaluation saved to {args.output_dir}")


if __name__ == "__main__":
    main()
