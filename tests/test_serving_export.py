import json
from pathlib import Path

import mlflow
import pandas as pd
import pytest
import torch
from torch_geometric.data import Data

from art_sim.training import export


@pytest.fixture
def graph() -> Data:
    """A path 0 - 1 - 2, with both directions of each edge."""
    return Data(edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]), num_nodes=3)


@pytest.fixture
def sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An olga.csv and artists.json for three artists, one without a name."""
    olga = pd.DataFrame(
        {
            "index": [0, 1, 2],
            "musicbrainz_id": ["a", "b", "c"],
        },
    )
    olga.to_csv(tmp_path / "olga.csv", index=False)

    artists = {"a": {"name": "Eminem"}, "c": {"name": "Dr. Dre"}}
    with (tmp_path / "artists.json").open("w") as f:
        json.dump(artists, f)

    monkeypatch.setattr(export, "RAW", tmp_path)
    monkeypatch.setattr(export, "ARTISTS", tmp_path / "artists.json")

    return tmp_path


def test_the_logged_model_loads_and_predicts(
    graph: Data,
    sources: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    torch.save(torch.tensor([[0.0], [1.0], [10.0]]), run_dir / "embeddings.pt")

    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    with mlflow.start_run():
        uri = export.log_similarity_model(run_dir, graph)

    result = mlflow.pyfunc.load_model(uri).predict(pd.DataFrame({"name": ["eminem"], "k": [2]}))

    assert result["musicbrainz_id"].tolist() == ["b", "c"]
