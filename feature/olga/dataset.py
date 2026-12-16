import logging
from pathlib import Path

import numpy as np
import torch
import torch_geometric.utils as pyg_utils
from numpy.typing import NDArray
from torch_geometric.data import Data, download_url

from olga.paths import PROCESSED, RAW
from olga.splits import SPLITS, prepare, train_val_test_split

logger = logging.getLogger(__name__)

# https://gitlab.com/fdlm/olga, pinned to the commit that published the graph
OLGA_URL = "https://gitlab.com/fdlm/olga/-/raw/{commit}/{name}"
OLGA_COMMIT = "f59f097"

RAW_FILES = (
    "olga.csv",
    "acousticbrainz.npy",
    "artist_connections.npz",
    "train_mask.npz",
    "val_mask.npz",
    "test_mask.npz",
)
PROCESSED_FILES = ("graph.pt", "splits.pt")

# node level tensors are shared between splits, so only these are stored per split
SPLIT_ATTRS = ("edge_index", "neighbors", "hidden", "hidden_nodes")

# seeds the random features of the ablation baseline
RANDOM_FEATURES_SEED = 2023


def _load_sparse(path: Path | str) -> tuple[NDArray, NDArray, tuple[int, int]]:
    """Expand a saved scipy CSR matrix."""
    npz = np.load(path)
    indptr, indices = npz["indptr"], npz["indices"]
    rows = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))

    return rows, indices, tuple(npz["shape"])


def download(raw_dir: Path | str = RAW) -> None:
    """Fetch the OLGA files from GitLab."""
    Path(raw_dir).mkdir(parents=True, exist_ok=True)

    for name in RAW_FILES:
        logger.info("Downloading %s", name)
        download_url(OLGA_URL.format(commit=OLGA_COMMIT, name=name), str(raw_dir))


def build_graph(raw_dir: Path | str = RAW) -> Data:
    """Assemble the full graph from the OLGA files, aligned by row position.

    Row i of olga.csv is:
        1. row i of the feature matrix,
        2. node i of the adjacency
        3. index i of the split masks.

    Args:
        raw_dir: Directory holding the downloaded OLGA files.

    Returns:
        The whole graph, carrying node features `x`, their random
        counterpart `rand_x`, and the three partition masks.
    """
    raw = Path(raw_dir)

    # artist_connections stores each undirected edge once
    rows, cols, (num_nodes, _) = _load_sparse(raw / "artist_connections.npz")
    source = torch.from_numpy(np.concatenate([rows, cols])).long()
    target = torch.from_numpy(np.concatenate([cols, rows])).long()

    data = Data(edge_index=torch.stack([source, target]), num_nodes=num_nodes)

    data.x = torch.from_numpy(np.load(raw / "acousticbrainz.npy"))
    generator = torch.Generator().manual_seed(RANDOM_FEATURES_SEED)
    data.rand_x = torch.rand(data.x.shape, generator=generator, dtype=data.x.dtype)

    for split in SPLITS:
        _, indices, _ = _load_sparse(raw / f"{split}_mask.npz")
        node_ids = torch.from_numpy(indices).long()
        data[f"{split}_mask"] = pyg_utils.index_to_mask(node_ids, size=num_nodes)

    return data


def build(raw_dir: Path | str = RAW, processed_dir: Path | str = PROCESSED) -> None:
    """Write the full graph and the pruned split views' edge tensors to disk.

    Args:
        raw_dir: Directory holding the downloaded OLGA files.
        processed_dir: Destination directory, created if missing.
    """
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    full = build_graph(raw_dir)
    graph = prepare(full)
    views = train_val_test_split(graph)

    graph.edge_index = full.edge_index.contiguous()
    torch.save(graph, processed_dir / PROCESSED_FILES[0])

    splits = {}
    for name, view in zip(SPLITS, views, strict=True):
        entry = {key: view[key] for key in SPLIT_ATTRS if key in view}
        entry["edge_index"] = entry["edge_index"].contiguous()
        splits[name] = entry

    torch.save(splits, processed_dir / PROCESSED_FILES[1])


def load(features: str = "acousticbrainz", processed_dir: Path | str = PROCESSED) -> tuple[Data, dict[str, Data]]:
    """Read the processed graph and its split views.

    Args:
        features: "acousticbrainz", or "random" for the ablation baseline.
        processed_dir: Directory the process stage wrote to.

    Returns:
        The full graph, and a view per split with the split's edges, sharing
        features and masks with the graph. Evaluation splits also carry
        `hidden` and `hidden_nodes`.

    Raises:
        FileNotFoundError: The process stage has not run.
    """
    processed_dir = Path(processed_dir)
    missing = [name for name in PROCESSED_FILES if not (processed_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing from {processed_dir}: {', '.join(missing)}. Run: uv run poe data")

    graph = torch.load(processed_dir / PROCESSED_FILES[0], weights_only=False)
    splits = torch.load(processed_dir / PROCESSED_FILES[1], weights_only=False)

    if features == "random":
        graph.x = graph.rand_x
    del graph.rand_x

    views = {}
    for name in SPLITS:
        view = Data(x=graph.x, num_nodes=graph.num_nodes, **splits[name])
        for mask in ("train_mask", "val_mask", "test_mask"):
            view[mask] = graph[mask]
        views[name] = view

    return graph, views
