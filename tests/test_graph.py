import torch
from torch_geometric.data import Data

from art_sim.data.splits import SPLITS, prepare
from art_sim.utils.constants import PaperStats


def test_raw_graph_matches_the_paper(raw_graph: Data) -> None:
    assert raw_graph.num_nodes == PaperStats.no_of_artists.value
    assert raw_graph.edge_index.size(1) // 2 == PaperStats.no_of_relations.value

    counts = tuple(raw_graph[f"{split}_mask"].sum().item() for split in SPLITS)
    assert counts == PaperStats.splits.value


def test_pruning_keeps_node_ids_and_disconnects_dropped_nodes(raw_graph: Data) -> None:
    pruned = prepare(raw_graph.clone())
    kept = pruned.train_mask | pruned.val_mask | pruned.test_mask
    source, target = pruned.edge_index

    assert pruned.num_nodes == raw_graph.num_nodes
    assert torch.equal(pruned.x, raw_graph.x)
    assert (~kept).any()
    assert (kept[source] & kept[target]).all()
