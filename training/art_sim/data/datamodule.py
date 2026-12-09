import lightning as L
from omegaconf import DictConfig
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
from torch_geometric.transforms import BaseTransform

from art_sim.data.dataset import NodeEmbeddingsDataset
from art_sim.data.splits import SPLITS
from art_sim.data.transforms import CalculatePositivesNegatives
from art_sim.utils.constants import DATA


class ArtistDataModule(L.LightningDataModule):
    """Serves neighbor loaders over the OLGA graph's train/val/test edge views."""

    def __init__(self, config: DictConfig) -> None:
        super().__init__()
        self.config = config

    def prepare_data(self) -> None:
        NodeEmbeddingsDataset(root=DATA, seed=self.config.train.seed)

    def setup(self, stage: str | None = None) -> None:
        self.dataset = NodeEmbeddingsDataset(
            root=DATA,
            features=self.config.model.features,
            seed=self.config.train.seed,
        )
        self.graph = self.dataset[0]
        self.num_nodes = self.graph.num_nodes

        self.train_data, self.val_data, self.test_data = (self.dataset.split(name, graph=self.graph) for name in SPLITS)

    def train_dataloader(self) -> NeighborLoader:
        return self._neighbor_loader(
            self.train_data,
            self.train_data.train_mask,
            transform=CalculatePositivesNegatives(),
            shuffle=True,
        )

    def val_dataloader(self) -> NeighborLoader:
        return self._neighbor_loader(
            self.val_data,
            self.val_data.val_mask,
            transform=CalculatePositivesNegatives(),
        )

    def test_dataloader(self) -> NeighborLoader:
        return self._neighbor_loader(
            self.test_data,
            self.test_data.test_mask,
            transform=CalculatePositivesNegatives(),
        )

    def predict_dataloader(self) -> NeighborLoader:
        # no transform: prediction is a forward pass, with no triplets to mine
        return self._neighbor_loader(self.graph, input_nodes=None)

    def _neighbor_loader(
        self,
        data: Data,
        input_nodes: Tensor | None = None,
        transform: BaseTransform | None = None,
        shuffle: bool = False,
    ) -> NeighborLoader:
        num_blocks = self.config.model.front.num_blocks
        # 1 hop when there are no conv layers, positives/negatives still need neighbors
        num_hops = num_blocks or 1

        return NeighborLoader(
            data=data,
            num_neighbors=[self.config.train.num_neighbors] * num_hops,
            input_nodes=input_nodes,
            transform=transform,
            batch_size=self.config.train.batch_size,
            shuffle=shuffle,
            num_workers=self.config.runtime.num_workers,
            # filter_per_worker only means anything once workers exist
            filter_per_worker=self.config.runtime.filter_per_worker,
            persistent_workers=self.config.runtime.num_workers > 0,
        )
