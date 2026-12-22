from collections.abc import Iterator
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from serving import MODEL_CODE
from serving.app import app


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Path, str]]:
    """A logged model of five artists on a line, two sharing a name, downloaded like a registered version."""
    tmp = tmp_path_factory.mktemp("model")
    np.save(tmp / "embeddings.npy", np.array([[0.0], [1.0], [10.0], [3.0], [20.0]], dtype=np.float32))
    pd.DataFrame(
        {
            "musicbrainz_id": ["a", "b", "c", "d", "e"],
            "name": ["Caribou", "Dr. Dre", "50 Cent", "Caribou", ""],
        }
    ).to_csv(tmp / "artists.csv", index=False)

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp / "mlruns").as_uri())
        with mlflow.start_run() as run:
            info = mlflow.pyfunc.log_model(
                artifact_path="model",
                python_model=str(MODEL_CODE),
                artifacts={"embeddings": str(tmp / "embeddings.npy"), "artists": str(tmp / "artists.csv")},
            )
        path = Path(mlflow.artifacts.download_artifacts(info.model_uri, dst_path=str(tmp / "download")))

        yield path, run.info.run_id


@pytest.fixture
def client(model_dir: tuple[Path, str], monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("MODEL_DIR", str(model_dir[0]))
    monkeypatch.setenv("MODEL_VERSION", "7")
    with TestClient(app) as client:
        yield client


def test_similar_groups_the_neighbours_by_artist(client: TestClient) -> None:
    matches = client.get("/similar", params={"artist": "Caribou", "k": 4}).json()["matches"]

    assert [m["artist"] for m in matches] == ["a", "d"]
    assert [n["musicbrainz_id"] for n in matches[0]["neighbours"]] == ["b", "d", "c", "e"]
    assert matches[0]["neighbours"][-1]["name"] is None


def test_an_unknown_artist_is_a_404_and_counted(client: TestClient) -> None:
    assert client.get("/similar", params={"artist": "Unknown"}).status_code == 404
    assert "similar_unknown_artists_total 1.0" in client.get("/metrics").text


def test_k_out_of_range_is_a_422(client: TestClient) -> None:
    assert client.get("/similar", params={"artist": "Caribou", "k": 0}).status_code == 422


def test_health_names_the_served_model(client: TestClient, model_dir: tuple[Path, str]) -> None:
    assert client.get("/health").json() == {"status": "ok", "model_version": "7", "run_id": model_dir[1]}
