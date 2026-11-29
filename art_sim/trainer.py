from pathlib import Path

import lightning as L
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from omegaconf import DictConfig

from art_sim.callbacks import JointNeighborhood, MetricsTable


def setup_callbacks(config: DictConfig, log_dir: Path) -> list[L.Callback]:
    callbacks: list[L.Callback] = [
        ModelCheckpoint(
            dirpath=log_dir,
            filename="best",
            monitor="val/ndcg",
            mode="max",
            save_top_k=1,
            save_last=True,
            enable_version_counter=False,
        ),
        MetricsTable(),
        JointNeighborhood(),
    ]

    if config.train.patience:
        callbacks.append(EarlyStopping(monitor="val/ndcg", patience=config.train.patience, mode="max"))

    return callbacks


def setup_trainer(config: DictConfig, log_dir: Path) -> L.Trainer:
    return L.Trainer(
        default_root_dir=log_dir,
        max_epochs=config.train.epochs,
        accelerator="auto",
        devices=1,
        callbacks=setup_callbacks(config, log_dir),
        logger=CSVLogger(save_dir=str(log_dir), name="", version=""),
        deterministic="warn",
        log_every_n_steps=10,
    )
