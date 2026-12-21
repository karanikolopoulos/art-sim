import math

import lightning as L
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch import Tensor
from torch.nn.modules.loss import TripletMarginLoss
from torch.optim.lr_scheduler import LambdaLR

from art_sim.data.triplet_mining import mine_triplets
from art_sim.models.back_end import BackEnd
from art_sim.models.front_end import FrontEnd
from art_sim.models.metrics import RankingMetric


def cosine_schedule_with_warmup(optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int) -> LambdaLR:
    """Ramp the learning rate linearly over `warmup_steps`, then decay it by a cosine to zero."""

    def scale(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)

        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, scale)


class Model(L.LightningModule):
    """Base model that connects the front end with the back end."""

    def __init__(self, config: DictConfig) -> None:
        super().__init__()
        self.save_hyperparameters(
            {group: OmegaConf.to_container(config[group], resolve=True) for group in ("model", "train")}
        )

        self.front_end = FrontEnd(config=config.model.front)
        self.back_end = BackEnd(config=config.model.back)

        self.config = config
        self.loss = TripletMarginLoss(margin=0.2, p=2)

    def setup(self, stage: str) -> None:
        """Build the ranking metrics and the summary input once the datamodule is set up."""
        datamodule = self.trainer.datamodule
        # prediction only runs forward passes, with nothing to rank
        if stage != "predict":
            self._build_rankings(datamodule)

        # two edgeless nodes, enough for the summary to size the lazy layers
        num_features = datamodule.graph.num_features
        self.example_input_array = (torch.zeros(2, num_features), torch.empty(2, 0, dtype=torch.long))

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        x = self.front_end(x, edge_index)
        x = self.back_end(x)
        # distances are measured between l2-normalised embeddings
        return F.normalize(x, p=2, dim=-1)

    def training_step(self, batch, batch_idx: int) -> Tensor:
        loss, _ = self._step(batch)

        self.log("train/loss", loss, on_step=False, on_epoch=True, batch_size=batch.batch_size)
        self.log("lr", self.lr_schedulers().get_last_lr()[0], prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx: int) -> Tensor:
        # hide the within-partition edges the model is scored on recovering
        loss, x = self._step(batch, mask=~batch.hidden)
        self.val_ranking.update(*self._seeds(batch, x))

        self.log("val/loss", loss, batch_size=batch.batch_size)

        return loss

    def test_step(self, batch, batch_idx: int) -> Tensor:
        loss, x = self._step(batch, mask=~batch.hidden)
        self.test_ranking.update(*self._seeds(batch, x))

        self.log("test/loss", loss, batch_size=batch.batch_size)

        return loss

    def predict_step(self, batch, batch_idx: int) -> tuple[Tensor, Tensor]:
        ids, x = self._seeds(batch, self(batch.x, batch.edge_index))
        return ids.cpu(), x.detach().cpu()

    def on_validation_epoch_end(self) -> None:
        # the sanity check runs a couple of batches, too few to rank the split
        if self.trainer.sanity_checking:
            self.val_ranking.reset()
            return

        self._log_ranking_scores(self.val_ranking, prefix="val")

    def on_test_epoch_end(self) -> None:
        self._log_ranking_scores(self.test_ranking, prefix="test")

    def configure_optimizers(self) -> dict:
        optimizer = torch.optim.Adam(self.parameters(), lr=self.config.train.learning_rate)

        total_steps = int(self.trainer.estimated_stepping_batches)
        scheduler = cosine_schedule_with_warmup(
            optimizer=optimizer,
            # warm up over the first epoch
            warmup_steps=total_steps // max(self.trainer.max_epochs, 1),
            total_steps=total_steps,
        )

        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    def _step(self, batch, mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        edge_index = batch.edge_index[:, mask] if mask is not None else batch.edge_index

        x = self(batch.x, edge_index)
        triplets = mine_triplets(batch, x)
        batch_loss = torch.stack([self.loss(a, p, n) for a, p, n in triplets])

        return batch_loss.mean(), x

    @staticmethod
    def _seeds(batch, x: Tensor) -> tuple[Tensor, Tensor]:
        """The batch's seed nodes and their embeddings, the rest being sampled neighbors."""
        return batch.n_id[: batch.batch_size], x[: batch.batch_size]

    def _build_rankings(self, datamodule: L.LightningDataModule) -> None:
        top_k = self.config.train.top_k
        self.val_ranking = RankingMetric(datamodule.val_data, top_k=top_k)
        self.test_ranking = RankingMetric(datamodule.test_data, top_k=top_k)

    def _log_ranking_scores(self, ranking: RankingMetric, prefix: str) -> None:
        ndcg, mrr = ranking.compute()
        ranking.reset()
        self.log_dict({f"{prefix}/ndcg": ndcg, f"{prefix}/mrr": mrr})
