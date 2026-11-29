import torch
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.metrics import LinkPredMRR, LinkPredNDCG
from torch_geometric.utils import mask_to_index, subgraph
from torchmetrics import Metric
from torchmetrics.functional.pairwise import pairwise_euclidean_distance
from torchmetrics.utilities import dim_zero_cat


class RankingMetric(Metric):
    """nDCG@k and MRR@k of an evaluation split, from embeddings collected batch by batch."""

    ids: list[Tensor]
    embeddings: list[Tensor]

    full_state_update = False  # update never reads the accumulated state

    def __init__(self, data: Data, top_k: int) -> None:
        super().__init__()
        self.split = data
        self.top_k = top_k
        self.add_state("ids", default=[], dist_reduce_fx="cat")
        self.add_state("embeddings", default=[], dist_reduce_fx="cat")

    def update(self, ids: Tensor, embeddings: Tensor) -> None:
        self.ids.append(ids)
        self.embeddings.append(embeddings.detach())

    def compute(self) -> tuple[float, float]:
        # the split lives on the CPU, and so does the matrix it indexes
        ids, embeddings = dim_zero_cat(self.ids).cpu(), dim_zero_cat(self.embeddings).cpu()

        collected = torch.zeros(self.split.num_nodes, dtype=torch.bool)
        collected[ids] = True

        if missing := int((self.split.hidden_nodes & ~collected).sum()):
            total = int(self.split.hidden_nodes.sum())
            raise ValueError(f"{missing} of {total} evaluation artists were never embedded")

        matrix = embeddings.new_full((self.split.num_nodes, embeddings.shape[1]), float("nan"))
        matrix[ids] = embeddings

        return get_embeddings_scores(matrix, self.split, top_k=self.top_k)


def get_embeddings_scores(embeddings: Tensor, data: Data, top_k: int = 200) -> tuple[float, float]:
    """Rank every evaluation artist against the others and score the ranking.

    Args:
        embeddings: The full (num_nodes, emb_size) embedding matrix.
        data: An evaluation split, carrying `hidden` and `hidden_nodes`.
        top_k: Cut-off for both metrics. The paper uses 200.

    Returns:
        nDCG@k and MRR@k, averaged over evaluation artists.
    """
    node_ids = mask_to_index(data.hidden_nodes)

    distances = pairwise_euclidean_distance(embeddings[node_ids])
    distances.fill_diagonal_(float("inf"))  # never retrieve the query itself

    # get the indices of the topk most similar embeddings
    k = min(top_k, len(node_ids))
    pred_index_mat = distances.topk(k, dim=1, largest=False).indices

    # the hidden edges are the ground truth, in global artist ids
    # pred_index_mat holds positions within node_ids, so edges are renumbered to match
    edge_label_index, _ = subgraph(
        node_ids,
        data.edge_index[:, data.hidden],
        relabel_nodes=True,
        num_nodes=data.num_nodes,
    )

    ndcg = LinkPredNDCG(k=top_k)
    mrr = LinkPredMRR(k=top_k)

    for metric in (ndcg, mrr):
        metric.update(pred_index_mat, edge_label_index)

    return ndcg.compute().item(), mrr.compute().item()
