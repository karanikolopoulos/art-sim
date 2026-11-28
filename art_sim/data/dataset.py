import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch_geometric.utils as pyg_utils
from numpy.typing import NDArray
from torch_geometric.data import Data, InMemoryDataset, download_url

from art_sim.data.splits import SPLITS, prepare, train_val_test_split
from art_sim.utils.constants import DATA, PROCESSED, RAW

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
PROCESSED_FILES = ("data.pt", "splits.pt")

# node level tensors are shared between splits, so only these are stored per split
SPLIT_ATTRS = ("edge_index", "neighbors", "hidden", "hidden_nodes")

DEFAULT_SEED = 2023


def _load_sparse(path: Path | str) -> tuple[NDArray, NDArray, tuple[int, int]]:
    """Expand a saved scipy CSR matrix."""
    npz = np.load(path)
    indptr, indices = npz["indptr"], npz["indices"]
    rows = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))

    return rows, indices, tuple(npz["shape"])


class NodeEmbeddingsDataset(InMemoryDataset):
    """The OLGA artist graph, downloaded and built on first use."""

    def __init__(
        self,
        root: Path | str = DATA,
        features: str = "acousticbrainz",
        seed: int = DEFAULT_SEED,
        transform: Callable[[Data], Data] | None = None,
    ) -> None:
        self.seed = seed
        super().__init__(str(root), transform, None)

        self.load(self.processed_paths[0])
        self._splits = torch.load(self.processed_paths[1], weights_only=False)

        if features == "random":
            self._data.x = self._data.rand_x
        del self._data.rand_x

    @property
    def raw_dir(self) -> str:
        return str(Path(self.root) / "raw")

    @property
    def processed_dir(self) -> str:
        return str(Path(self.root) / "processed")

    @property
    def raw_file_names(self) -> list[str]:
        return list(RAW_FILES)

    @property
    def processed_file_names(self) -> list[str]:
        return list(PROCESSED_FILES)

    def split(self, name: str, graph: Data | None = None) -> Data:
        """Assemble a split view of the graph.

        Args:
            name: One of "train", "val" or "test".
            graph: The stored graph, reused if already loaded (defaults is `self[0]`).

        Returns:
            A Data with the split's edges, sharing features and masks with the
            stored graph. Evaluation splits also carry `hidden` and `hidden_nodes`.
        """
        if name not in self._splits:
            raise ValueError(f"Unknown split {name!r}, expected one of {SPLITS}")

        graph = graph if graph is not None else self[0]
        view = Data(x=graph.x, num_nodes=graph.num_nodes, **self._splits[name])
        for mask in ("train_mask", "val_mask", "test_mask"):
            view[mask] = graph[mask]

        return view

    def download(self) -> None:
        self.download_raw(self.raw_dir)

    def process(self) -> None:
        self.build_splits(self.raw_dir, self.processed_dir, seed=self.seed)

    @staticmethod
    def download_raw(raw_dir: Path | str = RAW) -> None:
        """Fetch the OLGA files from GitLab."""
        Path(raw_dir).mkdir(parents=True, exist_ok=True)

        for name in RAW_FILES:
            logger.info("Downloading %s", name)
            download_url(OLGA_URL.format(commit=OLGA_COMMIT, name=name), str(raw_dir))

    @staticmethod
    def build_splits(
        raw_dir: Path | str = RAW, processed_dir: Path | str = PROCESSED, seed: int = DEFAULT_SEED
    ) -> None:
        """Build the graph and the split views, and write them to disk.

        Stored once alongside per-split edge tensors.
        Features and masks are identical across splits.

        Args:
            raw_dir: Directory holding the downloaded OLGA files.
            processed_dir: Destination directory, created if missing.
            seed: Seed for the random feature ablation.
        """
        processed_dir = Path(processed_dir)
        processed_dir.mkdir(parents=True, exist_ok=True)

        graph = prepare(NodeEmbeddingsDataset.build_graph(raw_dir, seed=seed))
        views = train_val_test_split(graph)

        graph.edge_index = graph.edge_index.contiguous()
        InMemoryDataset.save([graph], str(processed_dir / PROCESSED_FILES[0]))

        splits = {}
        for name, view in zip(SPLITS, views, strict=True):
            entry = {key: view[key] for key in SPLIT_ATTRS if key in view}
            entry["edge_index"] = entry["edge_index"].contiguous()
            splits[name] = entry

        torch.save(splits, processed_dir / PROCESSED_FILES[1])

    @staticmethod
    def build_graph(raw_dir: Path | str = RAW, seed: int = DEFAULT_SEED) -> Data:
        """Assemble the full graph from the OLGA files, aligned by row position.

        row i of olga.csv is:
            1. row i of the feature matrix,
            2. node i of the adjacency
            3. index i of the split masks.

        Args:
            raw_dir: Directory holding the downloaded OLGA files.
            seed: Seed for the random feature ablation.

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
        # random features for the ablation baseline
        generator = torch.Generator().manual_seed(seed)
        data.rand_x = torch.rand(data.x.shape, generator=generator, dtype=data.x.dtype)

        for split in SPLITS:
            _, indices, _ = _load_sparse(raw / f"{split}_mask.npz")
            node_ids = torch.from_numpy(indices).long()
            data[f"{split}_mask"] = pyg_utils.index_to_mask(node_ids, size=num_nodes)

        return data
