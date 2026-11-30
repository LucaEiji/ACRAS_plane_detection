import csv
import importlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
import torch

from acras.models.cnn import build_model


@pytest.mark.parametrize("matching", [True, False])
def test_compare_exports_matched_runs_only(tmp_path, monkeypatch, matching):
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
    for version, seed in (("v1", 42), ("v2", 42 if matching else 43)):
        run_dir = tmp_path / version
        run_dir.mkdir()
        model = build_model(version, (2,), 0.0)
        torch.save(
            {
                "config": {
                    "model": version, "seed": seed, "epochs": 1,
                    "mode": "single_day", "validation_fraction": 0.5,
                    "train_files": ["windows.parquet"],
                    "validation_files": [], "test_files": [],
                    "feature": "lf_spectrogram", "timezone": "Europe/Zurich",
                    "batch_size": 2, "channels": [2], "dropout": 0.0,
                },
                "epoch": 1,
                "validation_loss": metrics["loss"],
                "normalization": {"mean": 0.5, "std": 0.5},
                "model_state_dict": model.state_dict(),
            },
            run_dir / "best.pt",
        )
        history = [{"epoch": 1, "train": metrics, "validation": metrics}]
        (run_dir / "metrics.json").write_text(
            json.dumps({"history": history}), encoding="utf-8"
        )

    results = tmp_path / "results.csv"
    if not matching:
        with pytest.raises(ValueError, match="matching settings"):
            compare.compare(tmp_path, torch.device("cpu"))
        assert not results.exists()
        return

    compare.compare(tmp_path, torch.device("cpu"))
    with results.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 12
    assert {row["model"] for row in rows} == {"v1", "v2"}
    assert all(float(row["validation_loss"]) == 0.5 for row in rows)
    for name in ("validation_loss.png", "precision_recall.png", "threshold_f1.png"):
        assert (tmp_path / "figures" / name).stat().st_size > 0
