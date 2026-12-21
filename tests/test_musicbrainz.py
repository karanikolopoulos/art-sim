import urllib.error
from pathlib import Path

import pytest

from olga.musicbrainz import FIELDS, ArtistRetriever, MusicBrainzClient, shape
from olga.musicbrainz.client import MusicBrainzUnavailable

VOCABULARY = ["alternative rock", "pop"]

COLDPLAY = {
    "id": "cc197bad-dc9c-440d-a5b5-d52ba2e14234",
    "name": "Coldplay",
    "sort-name": "Coldplay",
    "type": "Group",
    "country": "GB",
    "area": {"name": "United Kingdom"},
    "begin-area": {"name": "London"},
    "life-span": {"begin": "1996-09", "end": None, "ended": False},
    "tags": [{"name": "pop", "count": 13}, {"name": "alternative rock", "count": 34}],
}


class StubClient:
    """Serves canned responses and records which entities were asked for."""

    def __init__(self, artists: list[dict]) -> None:
        self.artists = artists
        self.calls: list[str] = []

    def get(self, entity: str, **params: str | int) -> dict:
        self.calls.append(entity)
        if entity == "genre/all":
            return {"genres": [{"name": name} for name in VOCABULARY], "genre-count": len(VOCABULARY)}

        return {"artists": self.artists}


def test_shape_emits_exactly_the_stored_fields() -> None:
    assert shape(COLDPLAY, set(VOCABULARY)).keys() == set(FIELDS)


def test_a_second_run_fetches_nothing(tmp_path: Path) -> None:
    path = tmp_path / "artists.json"
    ArtistRetriever(StubClient([COLDPLAY])).run([COLDPLAY["id"]], path)

    again = StubClient([COLDPLAY])
    ArtistRetriever(again).run([COLDPLAY["id"]], path)

    assert again.calls == []


@pytest.mark.parametrize(("code", "gone"), [(404, True), (503, False)])
def test_only_a_missing_artist_counts_as_gone(monkeypatch: pytest.MonkeyPatch, code: int, gone: bool) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise urllib.error.HTTPError("", code, "", None, None)

    monkeypatch.setattr("urllib.request.urlopen", refuse)
    monkeypatch.setattr("time.sleep", lambda seconds: None)

    if gone:
        assert MusicBrainzClient().get("artist/a") is None
    else:
        with pytest.raises(MusicBrainzUnavailable):
            MusicBrainzClient().get("artist/a")
