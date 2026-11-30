import csv
import importlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
import torch

from acras.models.cnn import build_model


@pytest.mark.parametrize("case", ["legacy", "early_stopped", "mismatch", "truncated"])
def test_compare_exports_matched_runs_only(tmp_path, monkeypatch, case):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    compare = importlib.import_module("compare_cnn")
    evaluation = importlib.import_module("evaluate_cnn")
    monkeypatch.setattr(evaluation, "PROJECT_ROOT", tmp_path)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    pl.DataFrame(
        {
            "lf_spectrogram": [[[float(i)] * 4] * 4 for i in range(4)],
            "label": [0, 1, 0, 1],
            "window_start": [start + timedelta(minutes=i) for i in range(4)],
            "window_end": [start + timedelta(minutes=i, seconds=30) for i in range(4)],
        }
    ).write_parquet(tmp_path / "windows.parquet")

    metrics = {"loss": 0.5, "f1": 0.0, "pr_auc_average_precision": 0.5}
    for version in ("v1", "v2"):
        run_dir = tmp_path / version
        run_dir.mkdir()
        model = build_model(version, (2,), 0.0)
        schedule = {"epochs": 1}
        losses = [0.5]
        if case in ("early_stopped", "truncated"):
            schedule = {
                "epochs": 50,
                "early_stopping_patience": 3,
                "early_stopping_min_delta": 0,
            }
            if version == "v2":
                losses = [0.6, 0.5]
            losses += [0.5, 0.6] if case == "truncated" else [0.5, 0.6, 0.5]
        best_epoch = losses.index(0.5) + 1
        torch.save(
            {
                "config": {
                    "model": version, **schedule,
                    "seed": 43 if case == "mismatch" and version == "v2" else 42,
                    "mode": "single_day", "validation_fraction": 0.5,
                    "train_files": ["windows.parquet"],
                    "validation_files": [], "test_files": [],
                    "feature": "lf_spectrogram", "timezone": "Europe/Zurich",
                    "batch_size": 2, "channels": [2], "dropout": 0.0,
                },
                "epoch": best_epoch,
                "validation_loss": metrics["loss"],
                "normalization": {"mean": 0.5, "std": 0.5},
                "model_state_dict": model.state_dict(),
            },
            run_dir / "best.pt",
        )
        history = [
            {"epoch": epoch, "train": metrics, "validation": {**metrics, "loss": loss}}
            for epoch, loss in enumerate(losses, 1)
        ]
        (run_dir / "metrics.json").write_text(
            json.dumps({"history": history}), encoding="utf-8"
        )

    results = tmp_path / "results.csv"
    if case in ("mismatch", "truncated"):
        message = {
            "mismatch": "matching settings",
            "truncated": "ended before early stopping",
        }[case]
        with pytest.raises(ValueError, match=message):
            compare.compare(tmp_path, torch.device("cpu"))
        assert not results.exists()
        return

    compare.compare(tmp_path, torch.device("cpu"))
    with results.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 12
    assert {row["model"] for row in rows} == {"v1", "v2"}
    assert all(float(row["validation_loss"]) == 0.5 for row in rows)
    expected_epochs = {"v1": 4, "v2": 5} if case == "early_stopped" else dict.fromkeys(
        ("v1", "v2"), 1
    )
    assert {row["model"]: int(row["epochs_ran"]) for row in rows} == expected_epochs
    assert {row["stopped_early"] for row in rows} == {str(case == "early_stopped")}
    for name in ("validation_loss.png", "precision_recall.png", "threshold_f1.png"):
        assert (tmp_path / "figures" / name).stat().st_size > 0
