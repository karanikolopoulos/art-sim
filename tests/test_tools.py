from pathlib import Path
from types import SimpleNamespace

import torch
from omegaconf import OmegaConf

from art_sim.training.callbacks import EmbeddingWriter
from art_sim.utils.tools import get_run_name
from olga.dataset import data_digest


def test_embeddings_are_written_in_node_order(tmp_path: Path) -> None:
    generator = torch.Generator().manual_seed(0)
    shuffled = torch.randperm(64, generator=generator)
    expected = torch.rand(64, 8, generator=generator)

    trainer = SimpleNamespace(default_root_dir=str(tmp_path))
    predictions = [(ids, expected[ids]) for ids in shuffled.chunk(4)]
    EmbeddingWriter().write_on_epoch_end(trainer, None, predictions, [])

    assert torch.equal(torch.load(tmp_path / "embeddings.pt", weights_only=True), expected)


def test_run_name_is_stable() -> None:
    model = OmegaConf.create({"features": "acousticbrainz", "front": {"num_blocks": 3, "connection_dropout": 0.0}})
    train = OmegaConf.create({"num_neighbors": 25, "batch_size": 128, "learning_rate": 0.0001})

    assert get_run_name(model, train) == get_run_name(model, train)


def test_data_digest_follows_the_files(tmp_path: Path) -> None:
    paths = [tmp_path / "olga.csv", tmp_path / "artists.json"]

    for path in paths:
        path.write_text(path.name)

    digest = data_digest(paths)
    assert data_digest(paths) == digest

    paths[-1].write_text("fetched again")
    assert data_digest(paths) != digest
