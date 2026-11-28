import torch
from torch_geometric.data import Data

from art_sim.data.triplet_mining import mine_triplets


def test_mined_triplets_respect_the_masks(batch: Data) -> None:
    # each node's feature is its own position, so a triplet traces back to its nodes
    positions = torch.arange(batch.num_nodes, dtype=torch.float).unsqueeze(1)
    torch.manual_seed(0)
    triplets = mine_triplets(batch, positions)

    assert len(triplets) == batch.batch_size

    for i, (anchor, positive, negative) in enumerate(triplets):
        assert anchor.item() == i
        assert batch.positives[i][int(positive.item())]
        assert batch.negatives[i][int(negative.item())]
