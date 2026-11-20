"""Prepare flight observations and save them to data/interim."""

from datetime import date

import hydra
from omegaconf import DictConfig

from acras.data.aircraft_observations import prepare_aircraft_multi_days
from acras.paths import PROJECT_ROOT


@hydra.main(version_base=None, config_path="../configs", config_name="prepare_aircraft_observations")
def main(cfg: DictConfig) -> None:
    days = [date.fromisoformat(str(day)) for day in cfg.dates]
    count = prepare_aircraft_multi_days(
        days,
        PROJECT_ROOT / cfg.raw_dir,
        PROJECT_ROOT / cfg.output_dir,
        station_ids=list(cfg.station_ids),
        aircraft_classes_path=PROJECT_ROOT / cfg.aircraft_classes_path,
        raw_suffix=cfg.raw_suffix,
    )
    print(f"Saved {count:,} observations in total")


if __name__ == "__main__":
    main()
