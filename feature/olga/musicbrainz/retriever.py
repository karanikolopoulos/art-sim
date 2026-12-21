import json
import logging
from collections.abc import Iterable, Iterator, Sequence
from functools import cached_property
from itertools import batched
from pathlib import Path

from olga.constants import SCRAPED
from olga.musicbrainz.client import MusicBrainzClient, MusicBrainzUnavailable
from olga.musicbrainz.records import is_current, shape

logger = logging.getLogger(__name__)

# the most the search and browse endpoints return in one request
PAGE_SIZE = 100


class ArtistRetriever:
    """Fetches artist metadata a page of ids at a time, checkpointing as it goes."""

    def __init__(self, client: MusicBrainzClient | None = None) -> None:
        self.client = client or MusicBrainzClient()

    @cached_property
    def genres(self) -> set[str]:
        """The genre vocabulary, fetched once per run."""
        names = {genre["name"] for page in self._genre_pages() for genre in page["genres"]}
        logger.info("%d genres in the vocabulary", len(names))
        return names

    def fetch_page(self, mbids: Sequence[str]) -> dict[str, dict]:
        """Look up a page of artists in one search request.

        Args:
            mbids: At most `PAGE_SIZE` MusicBrainz artist ids.

        Returns:
            The artists the search returned, keyed by id. Empty when the search is unavailable.
        """
        query = " OR ".join(f"arid:{mbid}" for mbid in mbids)
        try:
            page = self.client.get("artist/", query=query, limit=len(mbids))
        except MusicBrainzUnavailable as error:
            logger.warning("%s, its ids are looked up one by one at the end", error)
            return {}

        if page is None:
            return {}

        return {artist["id"]: shape(artist, self.genres) for artist in page["artists"]}

    def fetch_one(self, mbid: str) -> dict | None:
        """Look up a single artist, following the redirect if the id was merged.

        Args:
            mbid: MusicBrainz artist id.

        Returns:
            The stored record, or None when MusicBrainz no longer has the id.
        """
        artist = self.client.get(f"artist/{mbid}", inc="tags")

        return None if artist is None else shape(artist, self.genres)

    def run(self, mbids: Iterable[str], path: Path = SCRAPED, checkpoint_every: int = 10) -> dict[str, dict]:
        """Fetch every id not already stored in `path`, and write the result back.

        Args:
            mbids: Artist ids to look up.
            path: JSON checkpoint, keyed by MusicBrainz id.
            checkpoint_every: Write to disk after this many pages.

        Returns:
            Every artist fetched so far, including earlier runs.
        """
        artists = self.load(path)
        pending = self._pending(mbids, artists)

        try:
            missed = self._fetch_pages(pending, artists, path, checkpoint_every)
            self._fetch_missed(missed, artists)
        finally:
            self._save(artists, path)

        logger.info("Done. %d artists in %s", len(artists), path)

        return artists

    @staticmethod
    def load(path: Path = SCRAPED) -> dict[str, dict]:
        """Read the checkpoint, or return an empty mapping when there is none."""
        if not Path(path).exists():
            return {}

        with Path(path).open(encoding="utf-8") as f:
            return json.load(f)

    def _genre_pages(self) -> Iterator[dict]:
        offset, total = 0, None

        while total is None or offset < total:
            page = self.client.get("genre/all", limit=PAGE_SIZE, offset=offset)
            if page is None:
                raise RuntimeError("Could not fetch the MusicBrainz genre vocabulary")

            yield page
            total = page["genre-count"]
            offset += PAGE_SIZE

    @staticmethod
    def _pending(mbids: Iterable[str], artists: dict[str, dict]) -> list[str]:
        """The ids to fetch: new ones, and stored ones written with other fields."""
        stored = {mbid for mbid, record in artists.items() if is_current(record)}
        if stale := len(artists) - len(stored):
            logger.info("Refetching %d records stored with other fields", stale)

        pending = [mbid for mbid in dict.fromkeys(mbids) if mbid not in stored]
        logger.info("%d artists to fetch, %d already stored", len(pending), len(stored))

        return pending

    def _fetch_pages(self, mbids: list[str], artists: dict[str, dict], path: Path, checkpoint_every: int) -> list[str]:
        """Search for `mbids` a page at a time into `artists`, and return the ids the search missed."""
        pages = list(batched(mbids, PAGE_SIZE))
        missed: list[str] = []

        for number, page in enumerate(pages, start=1):
            found = self.fetch_page(page)
            artists.update(found)
            missed.extend(mbid for mbid in page if mbid not in found)

            if number % checkpoint_every == 0:
                self._save(artists, path)
                logger.info("%d/%d pages", number, len(pages))

        return missed

    def _fetch_missed(self, mbids: list[str], artists: dict[str, dict]) -> None:
        """Look up each id the search missed into `artists`, and log the ones that no longer exist."""
        if not mbids:
            return

        logger.info("Looking up %d ids the search did not return", len(mbids))
        unavailable = []
        for mbid in mbids:
            if (artist := self.fetch_one(mbid)) is None:
                unavailable.append(mbid)
            else:
                artists[mbid] = artist

        if unavailable:
            logger.warning("%d ids are no longer in MusicBrainz: %s", len(unavailable), ", ".join(unavailable))

    @staticmethod
    def _save(artists: dict[str, dict], path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with Path(path).open("w", encoding="utf-8") as f:
            json.dump(artists, f, indent=2, ensure_ascii=False)
