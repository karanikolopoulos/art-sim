import torch.nn as nn
import torch_geometric.nn as pyg_nn
from omegaconf import DictConfig
from torch import Tensor


class BackEnd(nn.Module):
    def __init__(self, config: DictConfig) -> None:
        super().__init__()
        hidden_channels = config.hidden_channels
        self.emb_size = config.emb_size

        # fully connected neural net w/ two hidden layers
        # 2613/256 -> 256 -> 256 -> 100
        self.lin1 = pyg_nn.Linear(-1, hidden_channels)  # -1 infers input size from batch
        self.lin2 = pyg_nn.Linear(hidden_channels, hidden_channels)
        self.lin3 = pyg_nn.Linear(hidden_channels, self.emb_size)

        self.elu = nn.ELU()

    def forward(self, x: Tensor) -> Tensor:
        x = self.elu(self.lin1(x))
        x = self.elu(self.lin2(x))
        x = self.lin3(x)

        return x
