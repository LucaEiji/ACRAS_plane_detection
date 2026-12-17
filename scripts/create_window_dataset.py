"""Create daily window datasets and save them as Parquet."""

from datetime import date

import hydra
from omegaconf import DictConfig

from acras.data.window_dataset_builder import create_window_dataset_multi_days
from acras.paths import PROJECT_ROOT


@hydra.main(version_base=None, config_path="../configs", config_name="window_creation")
def main(cfg: DictConfig) -> None:
    days = [date.fromisoformat(str(day)) for day in cfg.dates]
    count = create_window_dataset_multi_days(
        days,
        PROJECT_ROOT / cfg.aircraft_dir,
        PROJECT_ROOT / cfg.raw_dir,
        PROJECT_ROOT / cfg.output_dir,
        timezone=cfg.timezone,
        distance_threshold_m=cfg.distance_threshold_m,
        window_seconds=cfg.window_seconds,
        stride=cfg.stride,
        features=list(cfg.features),
        engine_types=list(cfg.engine_types),
        remove_incomplete_windows=cfg.remove_incomplete_windows,
        label_interval_seconds=cfg.label_interval_seconds,
        raw_suffix=cfg.raw_suffix,
    )
    print(f"Saved {count:,} windows in total")


if __name__ == "__main__":
    main()
