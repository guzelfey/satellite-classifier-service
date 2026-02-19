import logging
from typing import Optional

import hydra
import pytorch_lightning as pl
from clearml import Task
from omegaconf import DictConfig
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    LearningRateMonitor,
)

from src.dataset import PlanetDataModule
from src.model import PlanetModel

log = logging.getLogger(__name__)

LOG_EVERY_N_STEPS = 50


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def train(cfg: DictConfig) -> Optional[float]:
    if cfg.logger.get("use_clearml", False):
        log.info("Initializing ClearML Task...")
        Task.init(
            project_name=cfg.logger.project_name,
            task_name=cfg.logger.task_name,
            auto_connect_frameworks={"pytorch": True, "matplotlib": True},
        )

    if cfg.get("seed"):
        pl.seed_everything(cfg.seed, workers=True)

    log.info("Instantiating DataModule")
    datamodule = PlanetDataModule(cfg)

    log.info("Instantiating Model")
    model = PlanetModel(
        num_classes=cfg.model.num_classes,
        learning_rate=cfg.model.lr,
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=cfg.paths.output_dir,
        monitor="val_f1",
        mode="max",
        save_top_k=1,
        filename="best_model",
        save_last=True,
    )

    early_stop_callback = EarlyStopping(
        monitor="val_f1",
        patience=cfg.train.patience,
        mode="max",
        verbose=True,
    )

    lr_monitor = LearningRateMonitor(logging_interval="step")

    trainer = pl.Trainer(
        default_root_dir=cfg.paths.output_dir,
        max_epochs=cfg.train.epochs,
        accelerator="auto",
        devices=1,
        log_every_n_steps=LOG_EVERY_N_STEPS,
        callbacks=[checkpoint_callback, early_stop_callback, lr_monitor],
        deterministic=True,
    )

    log.info("Starting training...")
    trainer.fit(model=model, datamodule=datamodule)

    return trainer.callback_metrics.get("val_f1")


if __name__ == "__main__":
    train()
