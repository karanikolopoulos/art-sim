from pathlib import Path

import torch
from omegaconf import OmegaConf

from art_sim.utils.tools import dump_embeddings, get_run_name


def test_embeddings_are_written_in_node_order(tmp_path: Path) -> None:
    generator = torch.Generator().manual_seed(0)
    shuffled = torch.randperm(64, generator=generator)
    expected = torch.rand(64, 8, generator=generator)

    dump_embeddings([(ids, expected[ids]) for ids in shuffled.chunk(4)], tmp_path)

    assert torch.equal(torch.load(tmp_path / "embeddings.pt", weights_only=True), expected)


def test_run_name_is_stable() -> None:
    model = OmegaConf.create({"features": "acousticbrainz", "front": {"num_blocks": 3, "connection_dropout": 0.0}})
    train = OmegaConf.create({"num_neighbors": 25, "batch_size": 128, "learning_rate": 0.0001})

    assert get_run_name(model, train) == get_run_name(model, train)
