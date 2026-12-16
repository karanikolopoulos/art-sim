import pytest
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader

import olga
from art_sim.data.transforms import CalculatePositivesNegatives
from olga.dataset import PROCESSED_FILES, RAW_FILES
from olga.paths import PROCESSED, RAW


def _require(directory, names, command: str) -> None:
    """Skip when a data stage has not been run yet."""
    missing = [name for name in names if not (directory / name).exists()]
    if missing:
        pytest.skip(f"missing {', '.join(missing)}, run: uv run poe data {command}")


@pytest.fixture(scope="session")
def raw_graph() -> Data:
    _require(RAW, RAW_FILES, "download")

    return olga.build_graph()


@pytest.fixture(scope="session")
def splits() -> dict[str, Data]:
    _require(PROCESSED, PROCESSED_FILES, "process")
    _, views = olga.load()

    return views


@pytest.fixture(scope="session")
def batch(splits: dict[str, Data]) -> Data:
    loader = NeighborLoader(
        splits["train"],
        num_neighbors=[25] * 3,
        input_nodes=splits["train"].train_mask,
        transform=CalculatePositivesNegatives(),
        batch_size=128,
    )

    return next(iter(loader))
