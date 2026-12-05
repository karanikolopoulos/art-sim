from pathlib import Path

import lightning as L
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, Logger, MLFlowLogger
from mlflow.utils.git_utils import get_git_commit
from mlflow.utils.mlflow_tags import MLFLOW_GIT_COMMIT
from omegaconf import DictConfig

from art_sim.data import OLGA_COMMIT
from art_sim.training.callbacks import BestScore, EmbeddingWriter, JointNeighborhood, MetricsTable
from art_sim.utils.constants import MLFLOW_EXPERIMENT, ROOT
from art_sim.utils.tools import config_digest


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
        BestScore(),
    ]

    if config.train.patience:
        callbacks.append(EarlyStopping(monitor="val/ndcg", patience=config.train.patience, mode="max"))

    return callbacks


def setup_loggers(config: DictConfig, run_dir: Path) -> list[Logger]:
    tags = {"config_digest": config_digest(config.model, config.train), "olga_commit": OLGA_COMMIT}
    # MLflow looks for the commit next to the entry point, which sits in the ignored .venv
    if commit := get_git_commit(str(ROOT)):
        tags[MLFLOW_GIT_COMMIT] = commit

    return [
        CSVLogger(save_dir=str(run_dir), name="", version=""),
        # MLFLOW_TRACKING_URI names the server, ./mlruns without it
        MLFlowLogger(
            experiment_name=MLFLOW_EXPERIMENT,
            run_name=config.run_name,
            tags=tags,
        ),
    ]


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
