import copy
import logging

import pandas as pd
import torch
import torch_geometric.utils as pyg_utils
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from torch_geometric.data import Data
from torch_geometric.utils.isolated import remove_isolated_nodes as rm_iso

logger = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")


def log_node_stats(edge_index: Tensor, label: str = "") -> None:
    """Log the node count and average node degree of an edge index.

    Args:
        edge_index: Edges to summarise, shaped (2, num_edges).
        label: Optional prefix identifying the split.
    """
    prefix = f"{label}: " if label else ""
    # only the nodes the edges touch, so the average leaves out isolated ones
    num_nodes = len(edge_index.unique())
    avg_deg = edge_index.size(1) / num_nodes

    logger.info("%sNodes: %d, average node degree: %.2f", prefix, num_nodes, avg_deg)


def log_count_per_split(data: Data) -> None:
    """Log how many nodes each partition mask selects."""
    counts = (data.train_mask.sum().item(), data.val_mask.sum().item(), data.test_mask.sum().item())
    logger.info(", ".join(f"{s}: {c}" for s, c in zip(SPLITS, counts, strict=True)))


def get_pairwise_partition_edges(data: Data) -> pd.DataFrame:
    """Count the edges running between every pair of partitions.

    Returns:
        A 3x3 frame indexed by partition, /2 because of undirected edges.
    """
    partition_edges = pd.DataFrame(index=list(SPLITS), columns=list(SPLITS))
    source, target = data.edge_index

    for from_s in SPLITS:
        for to_s in SPLITS:
            view = data[f"{from_s}_mask"][source] & data[f"{to_s}_mask"][target]

            partition_edges.loc[from_s, to_s] = view.sum() / 2
            partition_edges.loc[to_s, from_s] = view.sum() / 2

    return partition_edges.round(0).astype(int)


def _drop_isolated(data: Data, view: Tensor, keep_mask: Tensor, label: str) -> Data:
    """Take the nodes left isolated within a view of the edges out of their partition.

    Args:
        data: Graph to prune.
        view: Edge mask selecting the view the node must remain connected in.
        keep_mask: Union of the two partitions that are not being pruned.
        label: Partition being pruned, used by the logger.

    Returns:
        A graph with the same nodes, where the dropped ones belong to no partition and have no edges.
    """
    *_, iso_mask = rm_iso(data.edge_index[:, view], num_nodes=data.num_nodes)
    logger.info("Dropping %s isolated %s nodes", (~iso_mask & data[f"{label}_mask"]).sum(), label)

    keep = iso_mask | keep_mask
    source, target = data.edge_index

    pruned = copy.copy(data)
    pruned.edge_index = data.edge_index[:, keep[source] & keep[target]]
    for split in SPLITS:
        pruned[f"{split}_mask"] = data[f"{split}_mask"] & keep

    return pruned


def drop_isolated_nodes(data: Data) -> Data:
    """Drop every node that is isolated within its own partition's view, keeping node ids.

    There are 3 types of isolated node, one per view:
        1. Train nodes connected back to train nodes through a val/test node
        2. Val nodes connected back to train/val nodes through a test node
        3. Test nodes connected back to train/test nodes through a val node

    Returns:
        The graph with all three kinds out of every partition and without edges.
    """
    source, target = data.edge_index
    train_view = data.train_mask[source] & data.train_mask[target]
    data = _drop_isolated(data, train_view, data.val_mask | data.test_mask, "train")

    # val nodes that are connected back to the graph through a train node
    source, target = data.edge_index
    val_view = (~data.test_mask[source]) & (~data.test_mask[target])
    data = _drop_isolated(data, val_view, data.train_mask | data.test_mask, "val")

    # test nodes that are connected back to the graph through a val node
    source, target = data.edge_index
    test_view = (~data.val_mask[source]) & (~data.val_mask[target])
    data = _drop_isolated(data, test_view, data.train_mask | data.val_mask, "test")

    return data


def calculate_neighbors(data: Data) -> Data:
    """Attach each node's sorted neighbors as a `neighbors` tensor, one row per node, padded with -1."""
    # coalescing sorts by source then target, so each node's targets are contiguous
    edge_index = pyg_utils.coalesce(data.edge_index, num_nodes=data.num_nodes)
    (source, target), _ = pyg_utils.remove_self_loops(edge_index)

    degrees = pyg_utils.degree(source, data.num_nodes, dtype=torch.long)
    data.neighbors = pad_sequence(target.split(degrees.tolist()), batch_first=True, padding_value=-1)

    return data


def create_train_split(data: Data) -> Data:
    """Induce the train-to-train subgraph, keeping global node ids."""
    source, target = data.edge_index

    # train to train
    train_edge_index = data.train_mask[source] & data.train_mask[target]
    # not subgraph because of local node relabel
    train_data = data.edge_subgraph(train_edge_index)

    return calculate_neighbors(train_data)


def create_eval_split(data: Data, split: str) -> Data:
    """Build an evaluation split, flagging the edges inside it as the ones to recover.

    Args:
        data: The full graph, with the partition masks.
        split: "val" or "test".

    Returns:
        The graph without the other evaluation partition's edges, with `hidden` edges and `hidden_nodes`.
    """
    other = "test" if split == "val" else "val"
    mask = ~data[f"{other}_mask"]
    hidden_mask = data[f"{split}_mask"]

    source, target = data.edge_index

    # eval: eval/train to eval/train
    edge_index = mask[source] & mask[target]
    eval_data = data.edge_subgraph(edge_index)

    # calculate hidden edges, i.e. val to val or test to test
    source, target = eval_data.edge_index
    eval_data.hidden = hidden_mask[source] & hidden_mask[target]

    hidden_nodes = eval_data.edge_index[:, eval_data.hidden].unique()
    eval_data.hidden_nodes = pyg_utils.index_to_mask(hidden_nodes, size=eval_data.num_nodes)

    n_hidden = (eval_data.hidden.sum() / 2).int()
    logger.info("%s hidden edges between %d nodes", n_hidden, len(hidden_nodes))

    return calculate_neighbors(eval_data)


def prepare(data: Data) -> Data:
    """Log graph statistics and prune nodes isolated within any split view."""
    logger.info("is_directed: %s", data.is_directed())
    log_node_stats(data.edge_index)
    log_count_per_split(data)

    pairwise_edges = get_pairwise_partition_edges(data)
    data = drop_isolated_nodes(data)

    log_node_stats(data.edge_index)
    log_count_per_split(data)

    # pairwise edges per split, before and after removing isolated nodes
    pairwise_edges_non_isolated = get_pairwise_partition_edges(data)
    logger.info("Pairwise edges\n%s", pairwise_edges)
    logger.info("Pairwise edges non isolated\n%s", pairwise_edges_non_isolated)
    logger.info("Removed\n%s", pairwise_edges - pairwise_edges_non_isolated)

    return data


def train_val_test_split(data: Data) -> tuple[Data, Data, Data]:
    """Build all three splits from the prepared graph.

    Returns:
        The train, val and test graphs, in that order.
    """
    train_data = create_train_split(data)
    log_node_stats(train_data.edge_index, label="Train")

    val_data = create_eval_split(data, split="val")
    log_node_stats(val_data.edge_index, label="Validation")

    test_data = create_eval_split(data, split="test")
    log_node_stats(test_data.edge_index, label="Test")

    return train_data, val_data, test_data
