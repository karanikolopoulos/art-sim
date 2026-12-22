import torch
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.transforms import BaseTransform
from torch_geometric.utils import mask_to_index


class EmptyMaskError(ValueError):
    """An input node has no positive or no negative in its batch."""


def check_non_empty(n_id: Tensor, positives: Tensor, negatives: Tensor) -> None:
    """Raise EmptyMaskError if an input node has no positive or no negative."""
    for name, mask in (("positive", positives), ("negative", negatives)):
        if len(empty := mask_to_index(~mask.any(dim=1))):
            raise EmptyMaskError(f"input nodes {n_id[empty].tolist()} have no {name} in the batch")


class CalculatePositivesNegatives(BaseTransform):
    """Annotate a sampled batch with its positive and negative masks."""

    def forward(self, data: Data) -> Data:
        n_id, batch_size = data.n_id, data.batch_size  # global ids of the batch nodes, input nodes first
        neighbors = data.neighbors = data.neighbors[:batch_size]  # keep the input nodes' rows
        anchors = torch.arange(batch_size)  # local ids of the input nodes

        max_id = int(n_id.max())
        max_neighbor_id = int(neighbors.max())

        # global id -> position in the batch, -1 for nodes outside it
        size = max(max_id, max_neighbor_id) + 2  # largest global id seen, plus a slot for padding
        lookup = torch.full((size,), -1)  # every global id starts outside the batch
        lookup[n_id] = torch.arange(len(n_id))  # batch nodes map to their position

        # positives, neighbors in this batch
        local = lookup[neighbors]  # map neighbors to local ids, -1 padding reads the spare last slot
        in_batch = local >= 0  # drop padding and neighbors outside the batch
        rows = anchors.unsqueeze(1).expand_as(local)  # anchor of every neighbor entry
        positives = torch.zeros(batch_size, len(n_id), dtype=torch.bool)  # one row per anchor
        positives[rows[in_batch], local[in_batch]] = True  # mark each anchor's neighbors

        # negatives, non positives except the batch id
        negatives = ~positives  # everything that is not a neighbor
        negatives[anchors, anchors] = False  # an anchor is not its own negative

        check_non_empty(n_id, positives, negatives)

        data.positives, data.negatives = positives, negatives

        return data
