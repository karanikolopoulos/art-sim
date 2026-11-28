import pytest
from torch_geometric.data import Data


def test_train_split_holds_only_train_edges(splits: dict[str, Data]) -> None:
    train = splits["train"]
    source, target = train.edge_index

    assert (train.train_mask[source] & train.train_mask[target]).all()


@pytest.mark.parametrize("name", ["val", "test"])
def test_hidden_edges_are_exactly_the_within_partition_ones(splits: dict[str, Data], name: str) -> None:
    split = splits[name]
    source, target = split.edge_index
    within = split[f"{name}_mask"][source] & split[f"{name}_mask"][target]

    assert (split.hidden == within).all()
