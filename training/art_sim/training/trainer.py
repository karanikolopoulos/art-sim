import os
from pathlib import Path

import lightning as L
import mlflow
import torch
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, Logger, MLFlowLogger
from omegaconf import DictConfig

from art_sim.training.callbacks import EmbeddingWriter, JointNeighborhood, MetricsTable, Tracking


def setup_torch(seed: int) -> None:
    L.seed_everything(seed, workers=True)
    torch.set_float32_matmul_precision(os.getenv("MATMUL_PRECISION", "highest"))


def setup_callbacks(config: DictConfig, run_dir: Path) -> list[L.Callback]:
    callbacks: list[L.Callback] = [
        ModelCheckpoint(
            dirpath=run_dir,
            filename="best",
            monitor="val/ndcg",
            mode="max",
            save_top_k=1,
            save_last=True,
            enable_version_counter=False,
        ),
    ]

    # before the table, so its patience column counts the epoch it shows
    if config.train.patience:
        callbacks.append(EarlyStopping(monitor="val/ndcg", patience=config.train.patience, mode="max"))

    return [*callbacks, MetricsTable(), JointNeighborhood(), EmbeddingWriter(), Tracking()]


def setup_loggers(config: DictConfig, run_dir: Path) -> list[Logger]:
    loggers: list[Logger] = [CSVLogger(save_dir=str(run_dir), name="", version="")]

    if run := mlflow.active_run():
        # Lightning reads MLFLOW_TRACKING_URI on import, before .env is loaded
        loggers.append(MLFlowLogger(run_id=run.info.run_id, tracking_uri=mlflow.get_tracking_uri(), log_model=True))

    return loggers


def setup_trainer(config: DictConfig) -> L.Trainer:
    """Build the Trainer rooted at the Hydra run directory."""
    run_dir = Path(HydraConfig.get().runtime.output_dir).relative_to(Path.cwd())

    return L.Trainer(
        default_root_dir=run_dir,
        max_epochs=config.train.epochs,
        accelerator="auto",
        devices=1,
        callbacks=setup_callbacks(config, run_dir),
        logger=setup_loggers(config, run_dir),
        deterministic="warn",
        log_every_n_steps=10,
    )
