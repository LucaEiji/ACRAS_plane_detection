"""Replay evaluation days for a trained LF model using Hydra configuration."""

import json
from pathlib import Path
from typing import Any

import hydra
import torch
from hydra.utils import get_class
from omegaconf import DictConfig, OmegaConf

from acras.model.replay_evaluation import evaluate
from acras.model.replay_plots import (
    plot_confusion_matrices,
    plot_distance_errors,
    plot_engine_type_errors,
    plot_flyby_histograms,
)
from acras.paths import PROJECT_ROOT


def save_results(result: dict[str, Any], path: Path) -> None:
    """Save results as JSON without changing the original flyby timestamps."""
    flybys = [
        {**flyby, "start": flyby["start"].isoformat(), "end": flyby["end"].isoformat()}
        for flyby in result["flybys"]
    ]
    serializable = {**result, "flybys": flybys}
    path.write_text(
        json.dumps(serializable, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


@hydra.main(version_base=None, config_path="../configs", config_name="evaluate_replay")
def main(cfg: DictConfig) -> None:
    device = cfg.device
    if device == "auto":
        device = "cpu"
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"

    checkpoint = torch.load(
        PROJECT_ROOT / cfg.checkpoint, map_location=device, weights_only=True
    )
    model = get_class(checkpoint["model_class"])(time_bins=checkpoint["time_bins"])
    model.load_state_dict(checkpoint["model_state_dict"])

    result = evaluate(
        model,
        cfg.eval_days,
        device,
        cfg.engines_to_track,
        mean=checkpoint["mean"],
        std=checkpoint["std"],
        raw_dir=PROJECT_ROOT / cfg.raw_dir,
        aircraft_dir=PROJECT_ROOT / cfg.aircraft_dir,
        raw_suffix=cfg.raw_suffix,
        batch_size=cfg.batch_size,
        window_seconds=checkpoint["time_bins"],
        threshold=cfg.threshold,
        radius_m=cfg.radius_m,
        false_positive_radius_m=cfg.false_positive_radius_m,
        gap_seconds=cfg.gap_seconds,
    )

    output_dir = PROJECT_ROOT / cfg.output_dir
    output_dir.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, output_dir / "config.yaml", resolve=True)

    save_results(result, output_dir / "results.json")

    if cfg.save_plots:
        figures_dir = output_dir / "figures"
        figures_dir.mkdir()
        plot_confusion_matrices(result, figures_dir / "confusion_matrices.png")
        plot_flyby_histograms(result, figures_dir / "flyby_histograms.png")
        plot_engine_type_errors(result, figures_dir / "engine_type_errors.png")
        plot_distance_errors(result, figures_dir / "distance_errors.png")

    print(f"Evaluated {result['total_windows']} windows | Results: {output_dir}")


if __name__ == "__main__":
    main()
