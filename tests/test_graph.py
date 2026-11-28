from torch_geometric.data import Data

from art_sim.data.splits import SPLITS
from art_sim.utils.constants import PaperStats


def test_raw_graph_matches_the_paper(raw_graph: Data) -> None:
    assert raw_graph.num_nodes == PaperStats.no_of_artists.value
    assert raw_graph.edge_index.size(1) // 2 == PaperStats.no_of_relations.value

    counts = tuple(raw_graph[f"{split}_mask"].sum().item() for split in SPLITS)
    assert counts == PaperStats.splits.value
