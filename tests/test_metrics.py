import pytest
import torch
from torch_geometric.data import Data

from art_sim.models.metrics import RankingMetric, get_embeddings_scores


def test_scores_match_the_full_matrix_whatever_the_batch_order() -> None:
    # six artists, the first four evaluated, with 0-1 and 2-3 hidden
    split = Data(
        edge_index=torch.tensor([[0, 1, 2, 3, 4, 5], [1, 0, 3, 2, 5, 4]]),
        hidden=torch.tensor([True, True, True, True, False, False]),
        hidden_nodes=torch.tensor([True, True, True, True, False, False]),
        num_nodes=6,
    )
    embeddings = torch.randn(6, 4, generator=torch.Generator().manual_seed(0))
    metric = RankingMetric(split, top_k=3)

    for ids in (torch.tensor([3, 0]), torch.tensor([5, 1, 2])):
        metric.update(ids, embeddings[ids])

    assert metric.compute() == pytest.approx(get_embeddings_scores(embeddings, split, top_k=3))
