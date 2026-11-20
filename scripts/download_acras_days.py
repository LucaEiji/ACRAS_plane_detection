"""Download selected ACRAS days using Hydra configuration."""

import getpass
from datetime import date

import hydra
from omegaconf import DictConfig

from acras.data.api_download import download_acras_mutli_days
from acras.paths import PROJECT_ROOT


@hydra.main(version_base=None, config_path="../configs", config_name="download_acras")
def main(cfg: DictConfig) -> None:
    days = [date.fromisoformat(str(day)) for day in cfg.dates]
    api_key = getpass.getpass("Paste your ACRAS API key (hidden): ").strip()
    count = download_acras_mutli_days(
        dates=days,
        api_key=api_key,
        station_ids=list(cfg.station_ids),
        channels=list(cfg.channels),
        output_dir=PROJECT_ROOT / cfg.output_dir,
    )
    print(f"Downloaded {count:,} new chunks")


if __name__ == "__main__":
    main()
