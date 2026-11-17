"""Prepare flight observations and save them to data/interim."""

import hydra
from omegaconf import DictConfig

from acras.data.aircraft_observations import prepare_aircraft_observations
from acras.paths import PROJECT_ROOT


@hydra.main(version_base=None, config_path="../configs", config_name="prepare_data")
def main(cfg: DictConfig) -> None:
    count = prepare_aircraft_observations(
        PROJECT_ROOT / cfg.raw_dir,
        PROJECT_ROOT / cfg.output_file,
        station_ids=list(cfg.station_ids),
        aircraft_classes_path=PROJECT_ROOT / cfg.aircraft_classes_path,
    )
    print(f"Saved {count:,} observations to {PROJECT_ROOT / cfg.output_file}")


if __name__ == "__main__":
    main()
