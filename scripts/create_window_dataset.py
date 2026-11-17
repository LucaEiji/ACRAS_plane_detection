"""Create a daily window dataset and save it as Parquet."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import hydra
from omegaconf import DictConfig

from acras.data.window_dataset import create_window_dataset
from acras.paths import PROJECT_ROOT


@hydra.main(version_base=None, config_path="../configs", config_name="window_dataset")
def main(cfg: DictConfig) -> None:
    start = datetime.strptime(str(cfg.date), "%Y-%m-%d").replace(
        tzinfo=ZoneInfo(cfg.timezone)
    )
    engines = "-".join(sorted(cfg.engine_types))
    completeness = "complete" if cfg.remove_incomplete_windows else "all"
    variant = (
        f"{cfg.window_seconds}s_stride{cfg.stride}s_"
        f"{engines}_{cfg.distance_threshold_m}m_label{cfg.label_interval_seconds}s_"
        f"{completeness}"
    )
    output_file = PROJECT_ROOT / cfg.output_dir / variant / f"{cfg.date}.parquet"

    count = create_window_dataset(
        PROJECT_ROOT / cfg.aircraft_file,
        PROJECT_ROOT / cfg.raw_dir,
        output_file,
        start_time=start,
        end_time=start + timedelta(days=1),
        distance_threshold_m=cfg.distance_threshold_m,
        window_seconds=cfg.window_seconds,
        stride=cfg.stride,
        features=list(cfg.features),
        engine_types=list(cfg.engine_types),
        remove_incomplete_windows=cfg.remove_incomplete_windows,
        label_interval_seconds=cfg.label_interval_seconds,
    )
    print(f"Saved {count:,} windows to {output_file}")


if __name__ == "__main__":
    main()
