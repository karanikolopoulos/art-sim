import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import lightning as L
import torch
from lightning.pytorch.callbacks import BasePredictionWriter
from torch import Tensor

logger = logging.getLogger(__name__)


class EmbeddingWriter(BasePredictionWriter):
    """Write one embedding per artist, in olga.csv order, to the trainer's root directory."""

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
