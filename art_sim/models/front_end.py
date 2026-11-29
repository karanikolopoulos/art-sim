import torch.nn as nn
import torch_geometric.nn as pyg_nn
from omegaconf import DictConfig
from torch import Tensor
from torch_geometric.utils import dropout_edge


class FrontEnd(nn.Module):
    def __init__(self, config: DictConfig) -> None:
        super().__init__()

        modules = []
        for _ in range(config.num_blocks):
            module = pyg_nn.Sequential("x, edge_index", self._get_conv_block(config))
            modules.append(module)

        self.blocks = nn.ModuleList(modules)
        self.connection_dropout = config.connection_dropout

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        for block in self.blocks:
            edges, _ = dropout_edge(
                edge_index,
                p=self.connection_dropout,
                force_undirected=True,
                training=self.training,
            )
            x = block(x, edges)

        return x

    def _get_conv_block(self, config: DictConfig) -> list:
        return [
            (
                pyg_nn.SAGEConv(
                    in_channels=config.in_channels,
                    aggr=config.aggr,
                    out_channels=config.out_channels,
                ),
                "x, edge_index -> x",
            ),
            (nn.ELU(inplace=True), "x -> x"),
            (nn.BatchNorm1d(config.out_channels), "x -> x"),
        ]
