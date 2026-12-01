import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, ClassVar

import lightning as L
import pandas as pd
import torch
from hydra.core.utils import JobReturn
from hydra.experimental.callback import Callback as HydraCallback
from hydra.types import TaskFunction
from lightning.pytorch.callbacks import BasePredictionWriter
from omegaconf import DictConfig
from torch import Tensor
from tqdm import tqdm

logger = logging.getLogger(__name__)


class JobLogger(HydraCallback):
    """Log when a Hydra job starts and how it ends."""

    def on_job_start(self, config: DictConfig, *, task_function: TaskFunction, **kwargs: Any) -> None:
        logger.info("Starting %s", config.run_name)

    def on_job_end(self, config: DictConfig, job_return: JobReturn, **kwargs: Any) -> None:
        logger.info("Finished %s, %s", config.run_name, job_return.status.name.lower())


class MetricsTable(L.Callback):
    """Print a table of per-epoch metrics in the terminal, one row per epoch."""

    METRICS = ("lr", "train/loss", "val/loss", "val/ndcg", "val/mrr")
    FORMATTERS: ClassVar[dict[str, Callable[[float], str]]] = {
        # a decayed learning rate is 0.0000 in fixed point
        "lr": "{:.2e}".format,
        "train/loss": "{:.4f}".format,
        "val/loss": "{:.4f}".format,
        "val/ndcg": "{:.4f}".format,
        "val/mrr": "{:.4f}".format,
    }
    MIN_WIDTH = 10

    def __init__(self) -> None:
        self._rows: list[dict] = []

    @property
    def history(self) -> pd.DataFrame:
        if not self._rows:
            return pd.DataFrame(columns=["epoch", *self.METRICS]).set_index("epoch")

        return pd.DataFrame(self._rows).set_index("epoch")

    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        row = self._row(trainer)
        self._rows.append(row)

        first_epoch = len(self._rows) == 1
        line = pd.DataFrame([row]).to_string(
            index=False,
            header=first_epoch,
            col_space={name: max(self.MIN_WIDTH, len(name)) for name in row},
            formatters=self.FORMATTERS,
        )
        tqdm.write(line)

    def _row(self, trainer: L.Trainer) -> dict:
        metrics = trainer.callback_metrics
        row = {"epoch": trainer.current_epoch}

        if early_stopping := trainer.early_stopping_callback:
            row["patience"] = f"{early_stopping.wait_count}/{early_stopping.patience}"

        return row | {name: float(metrics[name]) if name in metrics else float("nan") for name in self.METRICS}


class EmbeddingWriter(BasePredictionWriter):
    """Write one embedding per artist, in node order, to the trainer's root directory."""

    def __init__(self) -> None:
        super().__init__(write_interval="epoch")

    def write_on_epoch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        predictions: Sequence[tuple[Tensor, Tensor]],
        batch_indices: Sequence[Any],
    ) -> None:
        node_ids = torch.cat([ids for ids, _ in predictions])
        embeddings = torch.cat([embedding for _, embedding in predictions])

        ordered = torch.empty_like(embeddings)
        ordered[node_ids] = embeddings

        path = Path(trainer.default_root_dir) / "embeddings.pt"
        torch.save(ordered, path)

        logger.info("Embeddings %s written to %s", tuple(ordered.shape), path)


class JointNeighborhood(L.Callback):
    """Log the mean size of a training batch's sampled subgraph once training ends."""

    def __init__(self) -> None:
        self._nodes = 0
        self._batches = 0

    def on_train_batch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule, outputs: Any, batch: Any, batch_idx: int
    ) -> None:
        self._nodes += batch.num_nodes
        self._batches += 1

    def on_train_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if not self._batches:
            return

        mean = self._nodes // self._batches
        total = trainer.datamodule.num_nodes
        logger.info("Joint neighborhood: %d of %d nodes per training batch (%.0f%%)", mean, total, 100 * mean / total)
