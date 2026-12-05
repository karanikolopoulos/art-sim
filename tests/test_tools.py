from pathlib import Path
from types import SimpleNamespace

import torch
from omegaconf import OmegaConf

from art_sim.data.dataset import PROCESSED_FILES
from art_sim.training.callbacks import EmbeddingWriter
from art_sim.utils.tools import data_digest, get_run_name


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


def test_data_digest_follows_the_processed_files(tmp_path: Path) -> None:
    for name in PROCESSED_FILES:
        (tmp_path / name).write_bytes(name.encode())
    digest = data_digest(tmp_path)
    assert data_digest(tmp_path) == digest

    (tmp_path / PROCESSED_FILES[-1]).write_bytes(b"rebuilt")

    assert data_digest(tmp_path) != digest
