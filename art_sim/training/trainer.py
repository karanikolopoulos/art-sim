from pathlib import Path

import lightning as L
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from omegaconf import DictConfig

from art_sim.training.callbacks import EmbeddingWriter, JointNeighborhood, MetricsTable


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
        MetricsTable(),
        JointNeighborhood(),
        EmbeddingWriter(),
    ]

    if config.train.patience:
        callbacks.append(EarlyStopping(monitor="val/ndcg", patience=config.train.patience, mode="max"))

    return callbacks


def setup_trainer(config: DictConfig) -> L.Trainer:
    """Build the Trainer rooted at the Hydra run directory."""
    run_dir = Path(HydraConfig.get().runtime.output_dir).relative_to(Path.cwd())

    return L.Trainer(
        default_root_dir=run_dir,
        max_epochs=config.train.epochs,
        accelerator="auto",
        devices=1,
        callbacks=setup_callbacks(config, run_dir),
        logger=CSVLogger(save_dir=str(run_dir), name="", version=""),
        deterministic="warn",
        log_every_n_steps=10,
    )
