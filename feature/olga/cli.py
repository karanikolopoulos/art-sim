import argparse
import logging
from collections.abc import Sequence

import pandas as pd

from olga.constants import ARTISTS, PROCESSED, RAW, RAW_FILES
from olga.musicbrainz import ArtistRetriever, MusicBrainzClient

logger = logging.getLogger(__name__)


def _require_raw(*names: str) -> None:
    """Exit with a hint to run `download` if any of `names` is missing from data/raw."""
    missing = [name for name in names if not (RAW / name).exists()]
    if not missing:
        return

    raise SystemExit(f"Missing from {RAW}: {', '.join(missing)}\nRun: uv run poe data download")


def download() -> None:
    """Fetch the OLGA files from GitLab into data/raw."""
    # imported here, so `scrape` runs without loading torch
    from olga import dataset

    dataset.download()
    logger.info("Raw files in %s", RAW)


def process() -> None:
    """Build the graph and the split tensors into data/processed."""
    from olga import dataset

    _require_raw(*RAW_FILES)
    dataset.build()
    logger.info("Processed files in %s", PROCESSED)


def fetch() -> None:
    """Fetch the artist metadata from Hugging Face into data/artists.json."""
    from olga import dataset

    dataset.fetch()
    logger.info("Artist metadata in %s", ARTISTS)


def scrape(limit: int | None = None, rate_limit: float = 1.0) -> None:
    """Collect the artist metadata from MusicBrainz into data/huggingface, resuming an earlier run.

    Args:
        limit: Fetch only the first N artists (100 at a time).
        rate_limit: Minimum seconds between requests.
    """
    _require_raw("olga.csv")

    mbids = pd.read_csv(RAW / "olga.csv").musicbrainz_id
    if limit:
        mbids = mbids.head(limit)

    ArtistRetriever(MusicBrainzClient(rate_limit=rate_limit)).run(mbids)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(levelname)s - %(name)s] [%(filename)s:%(lineno)d] %(message)s",
    )

    parser = argparse.ArgumentParser(prog="data", description="Drive a single data stage.")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("download", help=download.__doc__)
    commands.add_parser("process", help=process.__doc__)

    commands.add_parser("fetch", help=fetch.__doc__)

    scrape_parser = commands.add_parser("scrape", help="Collect the artist metadata from MusicBrainz.")
    scrape_parser.add_argument("--limit", type=int, default=None, help="fetch only the first N artists")
    scrape_parser.add_argument("--rate-limit", type=float, default=1.0, help="minimum seconds between requests")

    args = parser.parse_args(argv)

    match args.command:
        case "download":
            download()
        case "process":
            process()
        case "fetch":
            fetch()
        case "scrape":
            scrape(limit=args.limit, rate_limit=args.rate_limit)
