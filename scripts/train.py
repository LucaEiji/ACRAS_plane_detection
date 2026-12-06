"""Train the selected model using Hydra configuration."""

import hydra
from omegaconf import DictConfig, OmegaConf

from acras.paths import PROJECT_ROOT
from acras.training import train_model


@hydra.main(version_base=None, config_path="../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    dataset_dir = PROJECT_ROOT / cfg.dataset_dir
    train_files = [dataset_dir / f"{day}.parquet" for day in cfg.train_dates]
    val_files = [dataset_dir / f"{day}.parquet" for day in cfg.val_dates]
    test_files = [dataset_dir / f"{day}.parquet" for day in cfg.test_dates]
    output_dir = PROJECT_ROOT / cfg.output_dir
    output_dir.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, output_dir / "config.yaml", resolve=True)

    metrics = train_model(
        train_files, val_files, test_files, output_dir,
        model_config=cfg.model, **cfg.training
    )
    split = "Test" if cfg.training.evaluate_test else "Validation"
    print(f"{split} F1: {metrics['f1']:.3f} | Results: {output_dir}")


if __name__ == "__main__":
    main()
