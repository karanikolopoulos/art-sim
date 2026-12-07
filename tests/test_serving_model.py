import numpy as np
import pandas as pd
import pytest

from art_sim.serving.model import ArtistIndex, SimilarArtists
from art_sim.serving.schema import SIGNATURE


@pytest.fixture
def model() -> SimilarArtists:
    """Five artists on a line: two share a name, one has none."""
    artists = pd.DataFrame(
        {
            "musicbrainz_id": ["a", "b", "c", "d", "e"],
            "name": ["Caribou", "Dr. Dre", "50 Cent", "Caribou", np.nan],
        }
    )
    model = SimilarArtists()
    model.index = ArtistIndex(np.array([[0.0], [1.0], [10.0], [3.0], [20.0]], dtype=np.float32), artists)
    return model


def query(model: SimilarArtists, *names: str, k: int = 2) -> pd.DataFrame:
    return model.predict(None, pd.DataFrame({"name": list(names), "k": k}))


def test_neighbours_come_closest_first_without_the_query(model: SimilarArtists) -> None:
    result = query(model, "  dr. DRE ")

    assert result["musicbrainz_id"].tolist() == ["a", "d"]
    assert result["distance"].tolist() == pytest.approx([1.0, 2.0])


def test_a_shared_name_returns_the_neighbours_of_each_artist(model: SimilarArtists) -> None:
    assert query(model, "Caribou", k=1)["artist"].tolist() == ["a", "d"]


def test_an_unknown_name_gets_no_rows(model: SimilarArtists) -> None:
    result = query(model, "Unknown")

    assert result.empty
    assert result.columns.tolist() == SIGNATURE.outputs.input_names()
